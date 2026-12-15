import cc3d
import numpy as np
import pytest
from scipy import ndimage

from cellmap_analyze.process.contact_sites import ContactSites
from cellmap_analyze.util.grid_util import make_grid
from cellmap_analyze.util.zarr_util import create_multiscale_dataset
from tests.contact_site_fixture_helper import compute_contact_sites_ground_truth
from tests.test_utils import read_all


def _blobs(shape, seed, fraction=0.2, sigma=2):
    """Random smooth blobs, one ID per connected blob."""
    noise = np.random.default_rng(seed).standard_normal(shape)
    smooth = ndimage.gaussian_filter(noise, sigma)
    foreground = smooth > np.quantile(smooth, 1 - fraction)
    return cc3d.connected_components(foreground, connectivity=6).astype(np.uint32)


def _key(id_1, id_2):
    return (id_1 << 32) | id_2


def _assert_same_partition(a, b):
    """Same contact voxels, split into the same contact sites (IDs may differ)."""
    assert np.array_equal(a > 0, b > 0)
    m = a > 0
    joint = np.unique(np.stack([a[m], b[m]]), axis=1)
    assert joint.shape[1] == len(np.unique(a[m])) == len(np.unique(b[m]))


@pytest.mark.parametrize("vs", [(8, 8, 8), (16, 8, 8), (4, 6, 8)])
@pytest.mark.parametrize("contact_distance_nm", [8, 16, 24, 40])
def test_lines_match_original_kernel(vs, contact_distance_nm):
    """Default output is unchanged, and pair separation only splits it."""
    organelle_1 = _blobs((40, 40, 40), seed=1)
    organelle_2 = _blobs((40, 40, 40), seed=2)
    vs = np.array(vs)
    contact_distance_voxels = contact_distance_nm / vs.min()

    original = compute_contact_sites_ground_truth(
        organelle_1, organelle_2, contact_distance_nm, vs
    )
    contact_sites = ContactSites.get_ndarray_contact_sites(
        organelle_1, organelle_2, contact_distance_voxels, zero_pad=True,
        voxel_size=vs, contact_distance_nm=contact_distance_nm,
    )
    assert np.array_equal(contact_sites, original)

    by_pair, pair_keys = ContactSites.get_ndarray_contact_sites(
        organelle_1, organelle_2, contact_distance_voxels, zero_pad=True,
        voxel_size=vs, contact_distance_nm=contact_distance_nm,
        separate_by_pair=True,
    )
    assert np.array_equal(by_pair > 0, original > 0)
    assert np.array_equal(pair_keys > 0, by_pair > 0)
    # every contact site is one pair, and is inside one original contact site
    m = by_pair > 0
    assert len(np.unique(np.stack([by_pair[m], pair_keys[m]]), axis=1).T) == len(np.unique(by_pair[m]))
    assert len(np.unique(np.stack([by_pair[m], original[m]]), axis=1).T) == len(np.unique(by_pair[m]))


def _two_mitos_one_er():
    """Mito 1 and mito 2 touch side by side, 24 nm below one ER sheet (ID 7)."""
    mito = np.zeros((30, 30, 30), np.uint8)
    mito[4:10, 2:15, 2:28] = 1
    mito[4:10, 15:28, 2:28] = 2
    er = np.zeros_like(mito)
    er[12:16, 2:28, 2:28] = 7
    return mito, er


def test_separate_by_pair_splits_touching_contacts():
    mito, er = _two_mitos_one_er()
    voxel_size = np.array((8, 8, 8))
    kwargs = dict(zero_pad=True, voxel_size=voxel_size, contact_distance_nm=30)

    merged = ContactSites.get_ndarray_contact_sites(mito, er, 30 / 8, **kwargs)
    assert len(np.unique(merged[merged > 0])) == 1

    by_pair, pair_keys = ContactSites.get_ndarray_contact_sites(
        mito, er, 30 / 8, separate_by_pair=True, **kwargs
    )
    assert np.array_equal(by_pair > 0, merged > 0)
    assert set(np.unique(pair_keys[pair_keys > 0])) == {_key(1, 7), _key(2, 7)}
    assert len(np.unique(by_pair[by_pair > 0])) == 2
    # mito 1's half of the gap goes to pair (1, 7)
    assert np.all(pair_keys[9:13, 3:13, 3:27] == _key(1, 7))
    assert np.all(pair_keys[9:13, 17:27, 3:27] == _key(2, 7))


def test_strict_line_of_sight_blocks_lines_through_organelles():
    """ER 5 is 2 voxels thick (no interior), and ER 6 sits right behind it."""
    mito = np.zeros((30, 30, 30), np.uint8)
    mito[4:10, 2:28, 2:28] = 1
    er = np.zeros_like(mito)
    er[12:14, 2:28, 2:28] = 5
    er[14:20, 2:28, 2:28] = 6
    voxel_size = np.array((8, 8, 8))
    kwargs = dict(
        zero_pad=True, voxel_size=voxel_size, contact_distance_nm=40,
        separate_by_pair=True,
    )

    _, original = ContactSites.get_ndarray_contact_sites(mito, er, 5, **kwargs)
    _, strict = ContactSites.get_ndarray_contact_sites(
        mito, er, 5, mask_out_surface_voxels=True, **kwargs
    )
    # original: lines cross the thin ER 5 to its far face and on to ER 6
    assert np.any(original[13] == _key(1, 5))
    assert np.any(original == _key(1, 6))
    # strict: only ER 5's near face, nothing reaches ER 6
    assert set(np.unique(strict[strict > 0])) == {_key(1, 5)}
    assert np.all(strict[13] == 0) and np.any(strict[12] == _key(1, 5))
    assert np.all(strict[9:13, 3:27, 3:27] == _key(1, 5))


def _write(zarr_path, name, data, voxel_size, chunks):
    vol = create_multiscale_dataset(
        f"{zarr_path}/{name}",
        dtype=data.dtype,
        grid=make_grid(data.shape, voxel_size, chunks=chunks),
    )
    vol.write_index((0, 0, 0), vol.shape, data)
    return f"{zarr_path}/{name}/s0"


@pytest.mark.parametrize("strict_line_of_sight", [False, True])
@pytest.mark.parametrize("vs", [(8, 8, 8), (16, 8, 8)])
def test_separate_by_pair_blockwise_matches_whole_array(
    tmp_path, vs, strict_line_of_sight
):
    """Contact sites spanning many blocks merge only within their pair."""
    organelle_1 = _blobs((32, 32, 32), seed=3)
    organelle_2 = _blobs((32, 32, 32), seed=4)
    mito, er = _two_mitos_one_er()
    organelle_1[:30, :30, :30][mito > 0] = mito[mito > 0] + organelle_1.max()
    organelle_2[:30, :30, :30][er > 0] = er[er > 0] + organelle_2.max()
    # the mito-ER gap is 3 voxels: 24 nm at 8 nm, 48 nm at 16 nm in z
    contact_distance_nm = 48

    zarr_path = str(tmp_path / "test.zarr")
    path_1 = _write(zarr_path, "organelle_1", organelle_1, vs, (8, 8, 8))
    path_2 = _write(zarr_path, "organelle_2", organelle_2, vs, (8, 8, 8))
    output_path = f"{zarr_path}/contact_sites"
    cs = ContactSites(
        path_1, path_2, output_path, contact_distance_nm,
        minimum_volume_nm_3=0, num_workers=1,
        separate_by_pair=True, strict_line_of_sight=strict_line_of_sight,
    )
    cs.get_contact_sites()
    blockwise = read_all(f"{output_path}/s0")

    whole, pair_keys = ContactSites.get_ndarray_contact_sites(
        organelle_1, organelle_2, contact_distance_nm / min(vs),
        mask_out_surface_voxels=strict_line_of_sight, zero_pad=True,
        voxel_size=np.array(vs), contact_distance_nm=contact_distance_nm,
        separate_by_pair=True,
    )
    _assert_same_partition(blockwise, whole)
    # the two mitos' contacts with the ER stay apart
    mito_1, mito_2 = organelle_1.max() - 1, organelle_1.max()
    er_id = organelle_2.max()
    assert np.any(pair_keys == _key(int(mito_1), int(er_id)))
    assert np.any(pair_keys == _key(int(mito_2), int(er_id)))
