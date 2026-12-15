import numpy as np
import worldarray as wa
from cellmap_analyze.util import dask_util
from cellmap_analyze.util.dask_util import (
    create_block_from_index,
)
from cellmap_analyze.util.grid_util import crop_to_roi, grid_of, intersection
from cellmap_analyze.util.io_util import get_leaf_name_from_path, get_output_path_from_input_path
from cellmap_analyze.cythonizing.process_arrays import initialize_contact_site_array
from cellmap_analyze.cythonizing.bresenham3D import bresenham_3D_lines_by_pair
import logging
from cellmap_analyze.process.connected_components import ConnectedComponents
from scipy.spatial import KDTree
from cellmap_analyze.util.mixins import ComputeConfigMixin
from cellmap_analyze.util.zarr_util import create_multiscale_dataset, open_dataset
import cc3d

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class ContactSites(ComputeConfigMixin):
    def __init__(
        self,
        organelle_1_path,
        organelle_2_path,
        output_path,
        contact_distance_nm=30,
        minimum_volume_nm_3=None,
        num_workers=10,
        roi=None,
        chunk_shape=None,
        separate_by_pair=False,
        strict_line_of_sight=False,
    ):
        """
        A contact site is every voxel on a straight line between a surface
        voxel of organelle 1 and one of organelle 2 at most
        ``contact_distance_nm`` apart, plus every voxel in both organelles.

        ``strict_line_of_sight``: if True, a line is dropped when any voxel
        between its two endpoints belongs to either organelle (any object of
        either class). If False (the original behavior), only interior voxels
        (all 6 neighbors in the same object) block a line, so lines can pass
        through organelle parts thinner than 3 voxels and through the surface
        layer at corners.

        ``separate_by_pair``: if True, contact sites never join two different
        (organelle 1 ID, organelle 2 ID) pairs. Each contact voxel belongs to
        the pair of the shortest kept line through it (or, in an overlap, to
        the two objects there), and connected components are taken per pair,
        within and across blocks. If False (the original behavior), contacts
        from different pairs that touch become one contact site. Object IDs
        must be below 2**32.
        """
        super().__init__(num_workers)
        self.separate_by_pair = separate_by_pair
        self.strict_line_of_sight = strict_line_of_sight
        self.organelle_1_vol = open_dataset(organelle_1_path)
        self.organelle_2_vol = open_dataset(organelle_2_path)
        # Both organelles are read onto one grid: the element-wise minimum voxel
        # size, over the box both cover (or the voxels of it in roi)
        self.voxel_size = tuple(
            min(v1, v2)
            for v1, v2 in zip(
                self.organelle_1_vol.voxel_size, self.organelle_2_vol.voxel_size
            )
        )
        self.roi = roi
        organelle_1_grid = grid_of(self.organelle_1_vol, chunk_shape)
        self.grid = crop_to_roi(
            intersection(
                [organelle_1_grid, grid_of(self.organelle_2_vol)],
                self.voxel_size,
                chunks=organelle_1_grid.chunks,
            ),
            roi,
        )

        # Store contact distance in nm for physical distance calculations
        self.contact_distance_nm = contact_distance_nm

        # Use minimum voxel size across all dimensions
        min_voxel_size = float(min(self.voxel_size))
        self.contact_distance_voxels = float(contact_distance_nm / min_voxel_size)

        self.padding_voxels = int(np.ceil(self.contact_distance_voxels) + 1)
        # add one to ensure accuracy during surface area calculation since we need to make sure that neighboring ones are calculated

        if not get_leaf_name_from_path(output_path):
            output_path = (
                output_path
                + f"/{get_leaf_name_from_path(organelle_1_path)}_{get_leaf_name_from_path(organelle_2_path)}_contacts"
            )

        self.output_path = str(output_path).rstrip("/")

        if minimum_volume_nm_3 is None:
            minimum_volume_nm_3 = (
                np.pi * ((contact_distance_nm / 2) ** 2)
            ) * contact_distance_nm

        self.minimum_volume_nm_3 = minimum_volume_nm_3
        self.num_workers = num_workers
        self.voxel_volume = float(np.prod(self.voxel_size))
        self.voxel_face_area = float(self.voxel_size[1] * self.voxel_size[2])

        # Use helper function to generate blockwise path (handles root datasets correctly)
        blockwise_path = get_output_path_from_input_path(output_path, "_blockwise")

        self.contact_sites_blockwise_vol = create_multiscale_dataset(
            blockwise_path, dtype=np.uint64, grid=self.grid
        )
        # each blockwise contact voxel's (organelle 1 ID, organelle 2 ID) pair key,
        # so the merge across blocks only joins pieces of the same pair
        self.pair_keys_blockwise_vol = None
        if self.separate_by_pair:
            self.pair_keys_blockwise_vol = create_multiscale_dataset(
                get_output_path_from_input_path(output_path, "_blockwise_pair_keys"),
                dtype=np.uint64,
                grid=self.grid,
            )

    @staticmethod
    def get_ndarray_contact_sites(
        organelle_1,
        organelle_2,
        contact_distance_voxels,
        mask_out_surface_voxels=False,
        zero_pad=False,
        voxel_size=None,
        contact_distance_nm=None,
        separate_by_pair=False,
    ):
        """Contact sites between two label arrays on the same grid.

        ``mask_out_surface_voxels`` is ``strict_line_of_sight`` (see
        ``ContactSites``): every organelle voxel, not only interior ones,
        blocks the voxels between a line's endpoints.

        Returns the contact sites, labeled by connected component (26-connected).
        With ``separate_by_pair``, components are taken per pair and this
        returns ``(contact_sites, pair_keys)``, where ``pair_keys`` holds each
        contact voxel's ``organelle_1 ID << 32 | organelle_2 ID``: the pair of
        the shortest kept line through it (the smaller key on a tie).
        """
        if zero_pad:
            organelle_1 = np.pad(organelle_1, 1)
            organelle_2 = np.pad(organelle_2, 1)

        surface_voxels_1 = np.zeros_like(organelle_1, np.uint8)
        surface_voxels_2 = np.zeros_like(organelle_2, np.uint8)
        mask = np.zeros_like(organelle_1, np.uint8)
        overlap = np.zeros_like(organelle_1, np.uint8)
        initialize_contact_site_array(
            organelle_1,
            organelle_2,
            surface_voxels_1,
            surface_voxels_2,
            mask,
            overlap,
            mask_out_surface_voxels,
        )

        object_1_surface_voxel_coordinates = np.argwhere(surface_voxels_1)
        object_2_surface_voxel_coordinates = np.argwhere(surface_voxels_2)
        del surface_voxels_1, surface_voxels_2

        # contact voxels, each holding its pair key (or 1 when not separating
        # by pair); the overlap voxels are contact voxels from the start
        contact_pair_keys = np.zeros(organelle_1.shape, np.uint64)
        overlap_voxels = overlap.astype(bool)
        if separate_by_pair:
            max_id = max(int(organelle_1.max()), int(organelle_2.max()))
            if max_id >= 2**32:
                raise ValueError(
                    f"separate_by_pair needs object IDs below 2**32, got {max_id}"
                )
            labels_1 = organelle_1[tuple(object_1_surface_voxel_coordinates.T)].astype(np.uint64)
            labels_2 = organelle_2[tuple(object_2_surface_voxel_coordinates.T)].astype(np.uint64)
            contact_pair_keys[overlap_voxels] = (
                organelle_1[overlap_voxels].astype(np.uint64) << np.uint64(32)
            ) | organelle_2[overlap_voxels].astype(np.uint64)
        else:
            contact_pair_keys[overlap_voxels] = 1
        del organelle_1, organelle_2, overlap_voxels

        if len(object_1_surface_voxel_coordinates) and len(object_2_surface_voxel_coordinates):
            if voxel_size is not None and contact_distance_nm is not None:
                # anisotropic data: pair up surface voxels in physical space
                points_1 = object_1_surface_voxel_coordinates * np.asarray(voxel_size)
                points_2 = object_2_surface_voxel_coordinates * np.asarray(voxel_size)
                radius = contact_distance_nm
            else:
                points_1 = object_1_surface_voxel_coordinates
                points_2 = object_2_surface_voxel_coordinates
                radius = contact_distance_voxels
            # every surface voxel pair within the contact distance
            pairs = KDTree(points_1).sparse_distance_matrix(
                KDTree(points_2), radius, output_type="ndarray"
            )
            pair_index_1 = pairs["i"].astype(np.int64)
            pair_index_2 = pairs["j"].astype(np.int64)
            del pairs
            if separate_by_pair:
                pair_keys = (labels_1[pair_index_1] << np.uint64(32)) | labels_2[pair_index_2]
                line_voxel_size = (
                    np.asarray(voxel_size, dtype=np.float64)
                    if voxel_size is not None and contact_distance_nm is not None
                    else np.ones(3)
                )
            else:
                # every contact voxel is 1, so which line reaches it doesn't matter
                pair_keys = np.ones(len(pair_index_1), np.uint64)
                line_voxel_size = np.ones(3)
            # each voxel's shortest kept line so far; overlap voxels keep their pair
            contact_distance_squared = np.zeros(contact_pair_keys.shape, np.float64)
            contact_distance_squared[overlap.astype(bool)] = -1
            bresenham_3D_lines_by_pair(
                object_1_surface_voxel_coordinates,
                object_2_surface_voxel_coordinates,
                pair_index_1,
                pair_index_2,
                pair_keys,
                line_voxel_size,
                mask,
                overlap,
                contact_pair_keys,
                contact_distance_squared,
            )
            del contact_distance_squared

        # 26-connected since Bresenham lines step diagonally
        contact_sites = cc3d.connected_components(
            contact_pair_keys,
            connectivity=26,
            binary_image=not separate_by_pair,
        ).astype(np.uint64)

        if zero_pad:
            contact_sites = contact_sites[1:-1, 1:-1, 1:-1]
            contact_pair_keys = contact_pair_keys[1:-1, 1:-1, 1:-1]
        if separate_by_pair:
            return contact_sites, contact_pair_keys
        return contact_sites

    @staticmethod
    def calculate_block_contact_sites(
        block_index,
        grid: wa.Grid,
        organelle_1_vol: wa.WorldArray,
        organelle_2_vol: wa.WorldArray,
        contact_sites_blockwise_vol: wa.WorldArray,
        contact_distance_voxels,
        padding_voxels,
        contact_distance_nm,
        pair_keys_blockwise_vol=None,
        strict_line_of_sight=False,
    ):
        separate_by_pair = pair_keys_blockwise_vol is not None
        block = create_block_from_index(grid, block_index, padding=padding_voxels)
        organelle_1 = organelle_1_vol.read_onto(grid, block.read_begin, block.read_end)
        if not np.any(organelle_1):
            # if organelle_1 is empty, we can skip this block
            contact_sites_blockwise_vol.write_index(block.begin, block.end, 0)
            if separate_by_pair:
                pair_keys_blockwise_vol.write_index(block.begin, block.end, 0)
            return
        organelle_2 = organelle_2_vol.read_onto(grid, block.read_begin, block.read_end)
        if not np.any(organelle_2):
            # if organelle_2 is empty, we can skip this block
            contact_sites_blockwise_vol.write_index(block.begin, block.end, 0)
            if separate_by_pair:
                pair_keys_blockwise_vol.write_index(block.begin, block.end, 0)
            return
        # the full block shape, so the smaller blocks at the far ends get their own ids too
        global_id_offset = block.id * np.prod(grid.chunks, dtype=np.uint64)
        contact_sites = ContactSites.get_ndarray_contact_sites(
            organelle_1,
            organelle_2,
            contact_distance_voxels,
            mask_out_surface_voxels=strict_line_of_sight,
            voxel_size=grid.voxel_size,
            contact_distance_nm=contact_distance_nm,
            separate_by_pair=separate_by_pair,
        )
        if separate_by_pair:
            pair_keys = np.ascontiguousarray(contact_sites[1][block.inner])
            pair_keys_blockwise_vol.write_index(block.begin, block.end, pair_keys)
            # label inside the block only: near the edge of the padding, lines
            # whose far endpoint is outside the read are missing, so a padding
            # voxel can get another pair's key and join two pieces of the same
            # pair that don't touch. The merge across blocks connects blocks.
            contact_sites = cc3d.connected_components(
                pair_keys, connectivity=26, binary_image=False
            ).astype(np.uint64)
        else:
            contact_sites = contact_sites[block.inner]
        contact_sites[contact_sites > 0] += global_id_offset
        contact_sites_blockwise_vol.write_index(block.begin, block.end, contact_sites)

    def calculate_contact_sites_blockwise(self):
        num_blocks = dask_util.get_num_blocks(self.grid)
        dask_util.compute_blockwise_partitions(
            num_blocks,
            self.num_workers,
            self.compute_args,
            logger,
            f"calculating blockwise contact sites between {self.organelle_1_vol.level_path} and {self.organelle_2_vol.level_path}",
            ContactSites.calculate_block_contact_sites,
            self.grid,
            self.organelle_1_vol,
            self.organelle_2_vol,
            self.contact_sites_blockwise_vol,
            self.contact_distance_voxels,
            self.padding_voxels,
            self.contact_distance_nm,
            self.pair_keys_blockwise_vol,
            self.strict_line_of_sight,
        )

    def get_contact_sites(self):
        self.calculate_contact_sites_blockwise()

        # the blockwise contact sites are already on the grid, roi and all
        cc = ConnectedComponents(
            connected_components_blockwise_path=self.contact_sites_blockwise_vol.level_path,
            output_path=self.output_path,
            num_workers=self.num_workers,
            minimum_volume_nm_3=self.minimum_volume_nm_3,
            connectivity=3,
            delete_tmp=True,
            # pieces in neighboring blocks only join when their pair keys match
            object_labels_path=(
                self.pair_keys_blockwise_vol.level_path
                if self.separate_by_pair
                else None
            ),
        )
        cc.merge_connected_components_across_blocks()
        if self.separate_by_pair:
            dask_util.delete_tmp_dir_blockwise(
                self.pair_keys_blockwise_vol, self.num_workers, self.compute_args
            )
