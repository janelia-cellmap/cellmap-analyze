import pytest
from scipy import ndimage
from skimage import measure
from cellmap_analyze.process.connected_components import ConnectedComponents
from scipy.ndimage import gaussian_filter
import numpy as np
import networkx as nx

from cellmap_analyze.util.grid_util import grid_of, make_grid
from cellmap_analyze.util.zarr_util import create_multiscale_dataset, open_dataset
from tests.test_utils import read_all

import cc3d
import os


def _write_channel(path, arr, voxel_size=(1.0, 1.0, 1.0)):
    ds = create_multiscale_dataset(
        path,
        dtype=arr.dtype,
        grid=make_grid(arr.shape, voxel_size, chunks=(10, 10, 10)),
    )
    ds.write_index((0, 0, 0), ds.shape, arr)
    return f"{path}/s0"


def _networkx_ground_truth(nodes, edges):
    # oracle for get_connected_ids, kept independent of the production
    # (scipy-based) implementation under test
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    connected_ids = list(nx.connected_components(G))
    return sorted(connected_ids, key=min)


@pytest.mark.parametrize(
    "nodes, edges",
    [
        ([], []),
        ([1, 2, 3], []),  # no edges, all isolated
        ([1, 2], [(1, 2)]),  # single edge
        ([1, 2, 3], [(1, 1)]),  # self-loop
        ([1, 2, 3], [(1, 2), (1, 2), (1, 2)]),  # duplicate edges
        ([1, 2, 3, 4], [(1, 2), (3, 4)]),  # two disjoint pairs
        ([1, 2, 3], [(1, 5)]),  # edge endpoint not present in nodes
        ([5], []),  # single isolated node
    ],
)
def test_get_connected_ids_edge_cases(nodes, edges):
    expected = _networkx_ground_truth(nodes, edges)
    actual = ConnectedComponents.get_connected_ids(nodes, edges)
    # get_connected_ids returns lists (ids within a group are already
    # unique, so set-ness isn't needed); compare as sets of members
    assert [set(group) for group in actual] == expected


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("num_nodes", [10, 500, 5000])
def test_get_connected_ids_random(seed, num_nodes):
    rng = np.random.default_rng(seed)
    # sparse, non-contiguous ids, mirroring real blockwise-component labels
    nodes = rng.choice(num_nodes * 4, size=num_nodes, replace=False) + 1
    num_edges = int(num_nodes * rng.uniform(0.1, 1.5))
    edges = list(
        zip(
            rng.choice(nodes, size=num_edges),
            rng.choice(nodes, size=num_edges),
        )
    )

    expected = _networkx_ground_truth(nodes.tolist(), edges)
    actual = ConnectedComponents.get_connected_ids(nodes, edges)
    assert [set(group) for group in actual] == expected


@pytest.mark.parametrize(
    "minimum_volume_voxels, maximum_volume_voxels",
    [
        (0, np.inf),
        (1, np.inf),
        (7, np.inf),
        (9, np.inf),
        (64, np.inf),
        (65, np.inf),
        (4, 63),
    ],
)
def test_connected_components(
    tmp_zarr,
    connected_components,
    minimum_volume_voxels,
    maximum_volume_voxels,
    voxel_size,
):
    # Calculate volume correctly for both isotropic and anisotropic voxel sizes
    if np.isscalar(voxel_size):
        voxel_volume = voxel_size**3
    else:
        voxel_volume = float(np.prod(voxel_size))
    minimum_volume_nm_3 = minimum_volume_voxels * voxel_volume
    maximum_volume_nm_3 = maximum_volume_voxels * voxel_volume
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/intensity_image/s0",
        output_path=f"{tmp_zarr}/test_connected_components_minimum_volume_nm_3_{minimum_volume_nm_3}_maximum_volume_nm_3_{maximum_volume_nm_3}",
        intensity_threshold_minimum=127,
        minimum_volume_nm_3=minimum_volume_nm_3,
        maximum_volume_nm_3=maximum_volume_nm_3,
        num_workers=1,
        connectivity=1,
    )
    cc.get_connected_components()

    ground_truth = connected_components.copy()
    uniques, counts = np.unique(ground_truth, return_counts=True)
    relabeling_dict = dict(zip(uniques, [0] * len(uniques)))
    counts = counts[uniques > 0]
    uniques = uniques[uniques > 0]
    uniques = uniques[
        (counts >= minimum_volume_voxels) & (counts < maximum_volume_voxels)
    ]
    relabeling_dict.update({k: i + 1 for i, k in enumerate(uniques)})
    ground_truth = np.vectorize(relabeling_dict.get)(ground_truth)
    test_data = read_all(f"{tmp_zarr}/test_connected_components_minimum_volume_nm_3_{minimum_volume_nm_3}_maximum_volume_nm_3_{maximum_volume_nm_3}/s0")
    assert np.array_equal(
        test_data,
        ground_truth,
    )


def test_connected_components_filled(
    tmp_zarr,
    image_with_holes,
):
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/image_with_holes/s0",
        output_path=f"{tmp_zarr}/test_connected_components_hole_filling",
        intensity_threshold_minimum=1,
        num_workers=1,
        connectivity=1,
        fill_holes=True,
    )
    cc.get_connected_components()

    test_data = read_all(f"{tmp_zarr}/test_connected_components_hole_filling_filled/s0")

    ground_truth_filled = measure.label(image_with_holes > 0, connectivity=1).astype(
        np.uint64
    )
    ground_truth = np.zeros_like(ground_truth_filled)
    for id in np.unique(ground_truth_filled[ground_truth_filled > 0]):
        ground_truth += (
            ndimage.binary_fill_holes(
                ground_truth_filled == id, ndimage.generate_binary_structure(3, 1)
            ).astype(np.uint64)
            * id
        )

    assert np.array_equal(
        test_data,
        ground_truth,
    )


def test_connected_components_chunk_shape(
    tmp_zarr,
    image_with_holes,
):
    original_chunk_shape = grid_of(
        open_dataset(f"{tmp_zarr}/test_connected_components_hole_filling_filled/s0")
    ).chunks
    doubled_chunk_shape = tuple(2 * c for c in original_chunk_shape)
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/image_with_holes/s0",
        output_path=f"{tmp_zarr}/test_connected_components_hole_filling",
        intensity_threshold_minimum=1,
        num_workers=1,
        connectivity=1,
        fill_holes=True,
        chunk_shape=list(doubled_chunk_shape),
    )
    cc.get_connected_components()
    test_data_vol = open_dataset(
        f"{tmp_zarr}/test_connected_components_hole_filling_filled/s0"
    )
    test_data = test_data_vol.read_onto(grid_of(test_data_vol))

    ground_truth_filled = measure.label(image_with_holes > 0, connectivity=1).astype(
        np.uint64
    )
    ground_truth = np.zeros_like(ground_truth_filled)
    for id in np.unique(ground_truth_filled[ground_truth_filled > 0]):
        ground_truth += (
            ndimage.binary_fill_holes(
                ground_truth_filled == id, ndimage.generate_binary_structure(3, 1)
            ).astype(np.uint64)
            * id
        )
    assert (
        np.array_equal(
            test_data,
            ground_truth,
        )
        and grid_of(test_data_vol).chunks == doubled_chunk_shape
    )


def test_deduplicate_ids(
    tmp_zarr,
    duplicate_ids,
):
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/duplicate_ids/s0",
        output_path=f"{tmp_zarr}/duplicate_ids_fixed",
        num_workers=1,
        connectivity=1,
        deduplicate_ids=True,
    )
    cc.get_connected_components()
    test_data = read_all(f"{tmp_zarr}/duplicate_ids_fixed/s0")

    ground_truth = cc3d.connected_components(duplicate_ids, connectivity=6)

    assert np.array_equal(
        test_data,
        ground_truth,
    )


def test_noduplicate_ids(
    tmp_zarr,
    no_duplicate_ids,
):
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/no_duplicate_ids/s0",
        output_path=f"{tmp_zarr}/no_duplicate_ids_fixed",
        num_workers=1,
        connectivity=1,
        deduplicate_ids=True,
    )
    cc.get_connected_components()
    test_data = read_all(f"{tmp_zarr}/no_duplicate_ids/s0")

    ground_truth = cc3d.connected_components(no_duplicate_ids, connectivity=6)

    assert np.array_equal(
        test_data,
        ground_truth,
    ) and not os.path.exists(f"{tmp_zarr}/no_duplicate_ids_fixed")


@pytest.mark.parametrize("binarize", [True, False])
def test_binarize(tmp_zarr, binarizable_image, binarize):
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/binarizable_image/s0",
        output_path=f"{tmp_zarr}/binarizable_image_binarize_{binarize}",
        num_workers=1,
        connectivity=1,
        intensity_threshold_minimum=1 if binarize else -1,
        binarize=binarize,
    )
    cc.get_connected_components()
    test_data = read_all(f"{tmp_zarr}/binarizable_image_binarize_{binarize}/s0")

    ground_truth = cc3d.connected_components(
        binarizable_image, binary_image=binarize, connectivity=6
    )

    assert np.array_equal(
        test_data,
        ground_truth,
    )


@pytest.mark.parametrize(
    "gaussian_smoothing_sigma_voxels",
    [1, 1.5, 2, 4],
)
def test_gaussian_smoothing(
    tmp_zarr,
    intensity_image,
    voxel_size,
    gaussian_smoothing_sigma_voxels,
):
    # For anisotropic data, use minimum voxel size to convert sigma to nm
    if np.isscalar(voxel_size):
        gaussian_smoothing_sigma_nm = gaussian_smoothing_sigma_voxels * voxel_size
    else:
        gaussian_smoothing_sigma_nm = gaussian_smoothing_sigma_voxels * min(voxel_size)
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/intensity_image/s0",
        output_path=f"{tmp_zarr}/test_connected_components_gaussian_smoothing_sigma_nm_{gaussian_smoothing_sigma_nm}",
        intensity_threshold_minimum=5,
        gaussian_smoothing_sigma_nm=gaussian_smoothing_sigma_nm,
        num_workers=1,
        connectivity=1,
    )
    cc.get_connected_components()

    # For anisotropic data, calculate per-axis sigma values
    if np.isscalar(voxel_size):
        sigma_for_filter = gaussian_smoothing_sigma_voxels
    else:
        # Calculate per-axis sigma in voxels from the sigma in nm
        sigma_for_filter = tuple(
            gaussian_smoothing_sigma_nm / vs for vs in voxel_size
        )

    smoothed_image = (
        gaussian_filter(
            intensity_image.astype(np.float32),
            sigma=sigma_for_filter,
            mode="constant",
            cval=0,
        )
        > 5
    )
    ground_truth = cc3d.connected_components(smoothed_image, connectivity=6)
    test_data = read_all(
        f"{tmp_zarr}/test_connected_components_gaussian_smoothing_sigma_nm_{gaussian_smoothing_sigma_nm}/s0"
    )

    assert np.array_equal(
        test_data,
        ground_truth,
    )


def test_connected_components_consensus_config_majority_vote(tmp_path):
    # Nested inside one .zarr container -- matching every other test in this
    # file (via the tmp_zarr fixture) -- since create_multiscale_dataset's
    # "root dataset" path (a bare, non-.zarr-nested output path) has a
    # pre-existing, unrelated bug creating a fresh top-level zarr store.
    container = str(tmp_path / "consensus.zarr")
    shape = (12, 12, 12)
    input_a = np.zeros(shape, dtype=np.uint8)
    input_b = np.zeros(shape, dtype=np.uint8)
    input_c = np.zeros(shape, dtype=np.uint8)

    # all three inputs agree here
    input_a[2:8, 2:8, 2:8] = 1
    input_b[2:8, 2:8, 2:8] = 1
    input_c[2:8, 2:8, 2:8] = 1

    # only two of three inputs agree here -- should still pass a 2-of-3 vote
    input_a[9:11, 9:11, 9:11] = 1
    input_b[9:11, 9:11, 9:11] = 1

    path_a = _write_channel(f"{container}/input_a", input_a)
    path_b = _write_channel(f"{container}/input_b", input_b)
    path_c = _write_channel(f"{container}/input_c", input_c)

    cc = ConnectedComponents(
        output_path=f"{container}/consensus_out",
        consensus_config=[
            {"path": path_a, "intensity_threshold_minimum": 1},
            {"path": path_b, "intensity_threshold_minimum": 1},
            {"path": path_c, "intensity_threshold_minimum": 1},
        ],
        minimum_consensus_count=2,
        num_workers=1,
        connectivity=1,
    )
    cc.get_connected_components()

    result = read_all(f"{container}/consensus_out/s0")
    expected_mask = np.zeros(shape, dtype=bool)
    expected_mask[2:8, 2:8, 2:8] = True
    expected_mask[9:11, 9:11, 9:11] = True

    assert np.array_equal(result > 0, expected_mask)
    assert len(np.unique(result[result > 0])) == 2


def test_connected_components_consensus_config_unanimous_default(tmp_path):
    container = str(tmp_path / "consensus_unanimous.zarr")
    shape = (12, 12, 12)
    input_a = np.zeros(shape, dtype=np.uint8)
    input_b = np.zeros(shape, dtype=np.uint8)

    input_a[2:8, 2:8, 2:8] = 1
    input_b[2:6, 2:6, 2:6] = 1  # input_b only agrees on a sub-region

    path_a = _write_channel(f"{container}/input_a", input_a)
    path_b = _write_channel(f"{container}/input_b", input_b)

    cc = ConnectedComponents(
        output_path=f"{container}/consensus_out",
        consensus_config=[
            {"path": path_a, "intensity_threshold_minimum": 1},
            {"path": path_b, "intensity_threshold_minimum": 1},
        ],
        # minimum_consensus_count left at default -> unanimous (2 of 2)
        num_workers=1,
        connectivity=1,
    )
    cc.get_connected_components()

    result = read_all(f"{container}/consensus_out/s0")
    expected_mask = np.zeros(shape, dtype=bool)
    expected_mask[2:6, 2:6, 2:6] = True

    assert np.array_equal(result > 0, expected_mask)


def test_connected_components_consensus_config_mutually_exclusive_with_input_path(
    tmp_path,
):
    container = str(tmp_path / "consensus_bad.zarr")
    path_a = _write_channel(f"{container}/input_a", np.zeros((4, 4, 4), dtype=np.uint8))
    with pytest.raises(Exception):
        ConnectedComponents(
            output_path=f"{container}/bad_out",
            input_path=path_a,
            consensus_config=[{"path": path_a}],
        )


def test_connected_components_consensus_config_invalid_minimum_consensus(tmp_path):
    container = str(tmp_path / "consensus_bad2.zarr")
    path_a = _write_channel(f"{container}/input_a", np.zeros((4, 4, 4), dtype=np.uint8))
    path_b = _write_channel(f"{container}/input_b", np.zeros((4, 4, 4), dtype=np.uint8))
    with pytest.raises(Exception):
        ConnectedComponents(
            output_path=f"{container}/bad_out",
            consensus_config=[{"path": path_a}, {"path": path_b}],
            minimum_consensus_count=3,
        )


def test_connected_components_roi(tmp_zarr, intensity_image, voxel_size):
    # only the voxels whose centres are in the roi (nm) are labelled, and the
    # output covers just them
    begin, end = np.array((1, 3, 2)), np.array((10, 9, 11))
    output_path = f"{tmp_zarr}/test_connected_components_roi"
    cc = ConnectedComponents(
        input_path=f"{tmp_zarr}/intensity_image/s0",
        output_path=output_path,
        intensity_threshold_minimum=127,
        num_workers=1,
        connectivity=1,
        roi=(tuple(begin * voxel_size), tuple(end * voxel_size)),
    )
    cc.get_connected_components()

    crop = tuple(slice(b, e) for b, e in zip(begin, end))
    ground_truth = measure.label(intensity_image[crop] >= 127, connectivity=1)
    test_vol = open_dataset(f"{output_path}/s0")
    test_data = test_vol.read_onto(grid_of(test_vol))
    assert np.allclose(test_vol.corner, begin * voxel_size)
    assert test_data.shape == ground_truth.shape
    # the same objects, whatever their ids
    pairs = np.unique(np.stack([test_data.ravel(), ground_truth.ravel()]), axis=1)
    assert pairs.shape[1] == len(np.unique(test_data)) == len(np.unique(ground_truth))


@pytest.mark.parametrize(
    "voxels, connectivity",
    [
        # 10^3 blocks; blocks 1 and 2 on every axis are interior (not at the far end)
        ([(19, 20, 15), (20, 19, 15)], 2),  # diagonal across a block edge
        ([(19, 20, 15), (20, 19, 15)], 3),
        ([(19, 20, 19), (20, 19, 20)], 3),  # diagonal across a block corner
    ],
)
def test_diagonal_across_interior_block_edge(tmp_path, voxels, connectivity):
    """Voxels touching only diagonally across a block edge or corner merge.

    Each one is in the padding of the only block that reads both, so the
    merge has to keep touching pairs from two different neighboring blocks.
    """
    image = np.zeros((40, 40, 40), dtype=np.uint8)
    for voxel in voxels:
        image[voxel] = 1
    input_path = _write_channel(str(tmp_path / "test.zarr/image"), image)
    output_path = str(tmp_path / "test.zarr/cc")
    ConnectedComponents(
        output_path=output_path,
        input_path=input_path,
        intensity_threshold_minimum=1,
        connectivity=connectivity,
        num_workers=1,
    ).get_connected_components()
    output = read_all(f"{output_path}/s0")
    assert len(np.unique(output[output > 0])) == 1
