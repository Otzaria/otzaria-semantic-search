"""tools/ivf/build_ivf.py on tiny synthetic segments and warehouses.

Each test writes an OXV segment holding only what the tool reads -- the header with a
correct CRC, the directory, CODEC_PARAMS, SLOT_KEYS, VECTORS, VECTOR_SCALES and BLOCK_CRCS
-- and, where needed, a warehouse in the layout of src/distribution/warehouse.rs.

Run with `python -m pytest tools/ivf/test_build_ivf.py`; needs numpy and faiss-cpu==1.16.1.
"""

import hashlib
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

spec = importlib.util.spec_from_file_location("build_ivf", Path(__file__).with_name("build_ivf.py"))
ivf = importlib.util.module_from_spec(spec)
sys.modules["build_ivf"] = ivf
spec.loader.exec_module(ivf)

BLOCKSUMMED = ivf.SECTION_BLOCKSUMMED


def unit(rng, n, d):
    x = rng.standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sha(i: int, salt: str = "") -> bytes:
    return hashlib.sha256(f"{salt}{i}".encode()).digest()


def write_oxv(path, *, format_version, codec_id, dim, keys, params, vectors, scales=None,
              flags=ivf.FLAG_BASE, segment_id=b"\x11" * 16):
    """A segment with the sections the tool reads, every CRC correct."""
    n = len(keys)
    sections = [(ivf.CODEC_PARAMS, 0, 1, params, 1 if params else 0)]
    sections.append((ivf.SLOT_KEYS, BLOCKSUMMED, keys.shape[1], keys.tobytes(), n))
    sections.append((ivf.VECTORS, BLOCKSUMMED, vectors.shape[1] * vectors.itemsize, vectors.tobytes(), n))
    if scales is not None:
        sections.append((ivf.VECTOR_SCALES, BLOCKSUMMED, 4, scales.astype("<f4").tobytes(), n))
    body, directory, offset = b"", [], ivf.HEADER_LEN
    block_crcs = []
    for kind, flags_, elem, data, count in sections:
        pad = (-offset) % 64
        body += b"\0" * pad
        offset += pad
        crc = 0 if flags_ & BLOCKSUMMED else zlib.crc32(data)
        directory.append((kind, flags_, elem, offset, len(data), count, crc))
        if flags_ & BLOCKSUMMED:
            block_crcs += [zlib.crc32(data[i:i + ivf.BLOCK_SIZE]) for i in range(0, len(data), ivf.BLOCK_SIZE)]
        body += data
        offset += len(data)
    crcs = np.array(block_crcs, "<u4").tobytes()
    pad = (-offset) % 64
    body += b"\0" * pad
    directory.append((ivf.BLOCK_CRCS, 0, 4, offset + pad, len(crcs), len(block_crcs), zlib.crc32(crcs)))
    body += crcs
    header = bytearray(ivf.HEADER_LEN)
    header[:8] = ivf.MAGIC
    struct.pack_into("<IIIHHII", header, 8, format_version, ivf.HEADER_LEN, flags, dim, codec_id,
                     ivf.BLOCK_SIZE, len(directory))
    header[32:48] = segment_id
    header[80:112] = hashlib.sha256(params).digest()
    struct.pack_into("<Q", header, 112, n)
    for i, entry in enumerate(directory):
        struct.pack_into("<HHIQQQI", header, ivf.DIRECTORY_OFFSET + 40 * i, *entry)
    struct.pack_into("<I", header, ivf.HEADER_CRC_OFFSET, zlib.crc32(bytes(header[:ivf.HEADER_CRC_OFFSET])))
    path.write_bytes(bytes(header) + body)
    return path


def f32_params(dim):
    return struct.pack("<II", 1, dim)


def write_warehouse(directory, shas, vectors, *, records=None, index_entries=None):
    directory.mkdir(parents=True, exist_ok=True)
    records = len(shas) if records is None else records
    (directory / "warehouse.json").write_text(json.dumps({
        "format": ivf.WAREHOUSE_FORMAT, "version": 1, "records": records, "batches": [],
        "identity": {"family_id": "test", "tokenizer_checksum": "0", "embedding_dim": vectors.shape[1],
                     "pooling": "mean", "max_tokens": 512,
                     "passage_package": {"checksum": "0", "quantization": "fp32"}}}))
    vectors.astype("<f4").tofile(directory / "vectors.f32")
    (directory / "keys.bin").write_bytes(b"".join(shas))
    if index_entries is None:
        index_entries = sorted((s, r) for r, s in enumerate(shas))
    index = ivf.INDEX_MAGIC + struct.pack("<Q", len(index_entries))
    index += b"".join(s + struct.pack("<Q", r) for s, r in index_entries)
    (directory / "index.bin").write_bytes(index)
    return directory


def segment_over(tmp_path, shas, slot_records, d, format_version=3, name="seg.oxv", flags=ivf.FLAG_BASE):
    """A segment whose slot i holds warehouse record slot_records[i] (f32 codes of noise)."""
    width = ivf.key_len(format_version)
    keys = np.frombuffer(b"".join(shas[r][:width] for r in slot_records), np.uint8).reshape(-1, width)
    noise = np.zeros((len(keys), d), np.float32)  # the warehouse path must not read the codes
    return write_oxv(tmp_path / name, format_version=format_version, codec_id=ivf.CODEC_F32, dim=d,
                     keys=keys, params=f32_params(d), vectors=noise, flags=flags)


def run(*argv):
    return ivf.main([str(a) for a in argv])


def load(path):
    return faiss.read_index(str(path), faiss.IO_FLAG_MMAP_IFC)


# ── the segment ──


def test_header_crc_and_block_crcs_are_checked(tmp_path):
    rng = np.random.default_rng(0)
    keys = np.frombuffer(b"".join(sha(i)[:8] for i in range(10)), np.uint8).reshape(10, 8)
    path = write_oxv(tmp_path / "a.oxv", format_version=3, codec_id=ivf.CODEC_F32, dim=4, keys=keys,
                     params=f32_params(4), vectors=unit(rng, 10, 4))
    segment = ivf.Segment(path)
    assert segment.slot_count == 10 and segment.verify_crcs(2) == 2
    assert segment.segment_id == "11" * 16 and segment.kind == "base"
    vectors_at = segment.sections[ivf.VECTORS].offset
    del segment  # Windows writes no file that is mapped
    data = bytearray(path.read_bytes())
    data[100] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ivf.BuildError, match="header CRC"):
        ivf.Segment(path)
    data[100] ^= 1
    data[vectors_at + 5] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ivf.BuildError, match="CRC"):
        ivf.Segment(path).verify_crcs(2)


# ── decoding ──


def rot_segment(tmp_path, rng, n=40, dim=8, head=6, tail=2):
    out = head + tail
    rotation = np.linalg.qr(rng.standard_normal((dim, dim)))[0][:out].astype(np.float32)
    comp = rng.uniform(0.5, 2, head).astype(np.float32)
    lo = rng.uniform(-0.3, -0.1, tail).astype(np.float32)
    hi = rng.uniform(0.1, 0.3, tail).astype(np.float32)
    params = struct.pack("<IIIII", 1, dim, out, head, tail) + b"".join(
        a.astype("<f4").tobytes() for a in (comp, lo, hi, rotation))
    head_codes = rng.integers(-127, 128, (n, head)).astype(np.int8).view(np.uint8)
    nibbles = rng.integers(0, 16, (n, tail)).astype(np.uint8)
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    codes = np.concatenate([head_codes, packed], axis=1)
    scales = rng.uniform(0.001, 0.01, n).astype(np.float32)
    keys = np.frombuffer(b"".join(sha(i)[:8] for i in range(n)), np.uint8).reshape(n, 8)
    path = write_oxv(tmp_path / "rot.oxv", format_version=3, codec_id=ivf.CODEC_ROT_I8I4, dim=dim,
                     keys=keys, params=params, vectors=codes, scales=scales)
    return path, dict(rotation=rotation, comp=comp, lo=lo, hi=hi, head_codes=head_codes.view(np.int8),
                      nibbles=nibbles, scales=scales, head=head, tail=tail)


def test_a_vectorless_segment_is_refused(tmp_path):
    keys = np.frombuffer(b"".join(sha(i)[:8] for i in range(4)), np.uint8).reshape(4, 8)
    path = write_oxv(tmp_path / "v.oxv", format_version=3, codec_id=ivf.CODEC_F32, dim=4, keys=keys,
                     params=f32_params(4), vectors=unit(np.random.default_rng(1), 4, 4),
                     flags=ivf.FLAG_BASE | ivf.FLAG_VECTORLESS)
    with pytest.raises(ivf.BuildError, match="vectorless"):
        ivf.Segment(path)


def test_rot_i8i4_decodes_to_the_original_space_by_hand(tmp_path):
    rng = np.random.default_rng(1)
    path, p = rot_segment(tmp_path, rng)
    source = ivf.DecodedSource(ivf.Segment(path))
    got = source.rows(slice(0, 40))
    for i in range(40):
        y = [float(p["head_codes"][i, k]) * float(p["comp"][k]) * float(p["scales"][i]) for k in range(p["head"])]
        y += [float(p["lo"][k]) + float(p["nibbles"][i, k]) * (float(p["hi"][k]) - float(p["lo"][k])) / 15
              for k in range(p["tail"])]
        x = [sum(float(p["rotation"][r, c]) * y[r] for r in range(len(y))) for c in range(8)]
        norm = sum(v * v for v in x) ** 0.5
        np.testing.assert_allclose(got[i], np.array(x) / norm, atol=2e-6)
    np.testing.assert_array_equal(source.rows(np.array([3, 17, 39])), got[[3, 17, 39]])


def test_i8_sym_vec_decodes(tmp_path):
    rng = np.random.default_rng(2)
    codes = rng.integers(-127, 128, (5, 4)).astype(np.int8)
    scales = rng.uniform(0.01, 0.02, 5).astype(np.float32)
    keys = np.frombuffer(b"".join(sha(i)[:16] for i in range(5)), np.uint8).reshape(5, 16)
    path = write_oxv(tmp_path / "v.oxv", format_version=2, codec_id=ivf.CODEC_I8_SYM_VEC, dim=4, keys=keys,
                     params=f32_params(4), vectors=codes, scales=scales)
    x = codes.astype(np.float64) * scales[:, None]
    np.testing.assert_allclose(ivf.DecodedSource(ivf.Segment(path)).rows(slice(0, 5)),
                               x / np.linalg.norm(x, axis=1, keepdims=True), atol=1e-6)


def test_the_codec_params_must_hash_to_the_header(tmp_path):
    rng = np.random.default_rng(3)
    path, _ = rot_segment(tmp_path, rng)
    data = bytearray(path.read_bytes())
    data[80] ^= 1
    struct.pack_into("<I", data, ivf.HEADER_CRC_OFFSET, zlib.crc32(bytes(data[:ivf.HEADER_CRC_OFFSET])))
    path.write_bytes(bytes(data))
    with pytest.raises(ivf.BuildError, match="codec_params_sha256"):
        ivf.DecodedSource(ivf.Segment(path))


# ── the warehouse ──


@pytest.mark.parametrize("format_version", [2, 3])
def test_slots_map_to_their_warehouse_records(tmp_path, format_version):
    rng = np.random.default_rng(4)
    shas = [sha(i) for i in range(500)]
    vectors = unit(rng, 500, 8)
    wh = write_warehouse(tmp_path / "wh", shas, vectors)
    slot_records = rng.permutation(500)[:300]
    segment = ivf.Segment(segment_over(tmp_path, shas, slot_records, 8, format_version))
    source = ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)
    np.testing.assert_array_equal(source.slot_records, slot_records)
    np.testing.assert_array_equal(source.rows(slice(0, 300)), vectors[slot_records])
    np.testing.assert_array_equal(source.rows(np.array([5, 1, 299])), vectors[slot_records[[5, 1, 299]]])


def test_a_missing_key_is_refused(tmp_path):
    rng = np.random.default_rng(5)
    shas = [sha(i) for i in range(50)]
    wh = write_warehouse(tmp_path / "wh", shas[:49], unit(rng, 49, 4))
    segment = ivf.Segment(segment_over(tmp_path, shas, np.arange(50), 4))
    with pytest.raises(ivf.BuildError, match="1 slot key.*no record.*slot 49"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)


def test_two_records_sharing_the_stored_prefix_are_refused(tmp_path):
    rng = np.random.default_rng(6)
    shas = [sha(i) for i in range(20)]
    shas.append(shas[3][:8] + b"\xee" * 24)  # shares slot 3's 8 stored bytes
    wh = write_warehouse(tmp_path / "wh", shas, unit(rng, 21, 4))
    segment = ivf.Segment(segment_over(tmp_path, shas, np.arange(20), 4, format_version=3))
    with pytest.raises(ivf.BuildError, match="more than one warehouse record at its stored 8 bytes"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)


def test_format_2_resolves_a_shared_first_half_and_refuses_a_shared_key(tmp_path):
    rng = np.random.default_rng(7)
    shas = [sha(i) for i in range(20)]
    shas.append(shas[3][:8] + b"\xee" * 24)  # same first 8, other 16
    vectors = unit(rng, 21, 4)
    wh = write_warehouse(tmp_path / "wh", shas, vectors)
    segment = ivf.Segment(segment_over(tmp_path, shas, np.array([20, 3, 7]), 4, format_version=2))
    np.testing.assert_array_equal(ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2).slot_records,
                                  [20, 3, 7])
    shas.append(shas[5][:16] + b"\xee" * 16)  # same 16
    wh = write_warehouse(tmp_path / "wh2", shas, unit(rng, 22, 4))
    segment = ivf.Segment(segment_over(tmp_path, shas, np.array([5, 3]), 4, format_version=2, name="b.oxv"))
    with pytest.raises(ivf.BuildError, match="slot 0 key"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)


def test_a_repeated_slot_key_is_refused(tmp_path):
    rng = np.random.default_rng(8)
    shas = [sha(i) for i in range(10)]
    wh = write_warehouse(tmp_path / "wh", shas, unit(rng, 10, 4))
    segment = ivf.Segment(segment_over(tmp_path, shas, np.array([1, 2, 1]), 4))
    with pytest.raises(ivf.BuildError, match="repeats a key"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)


def test_an_index_that_is_not_the_keys_is_refused(tmp_path):
    rng = np.random.default_rng(9)
    shas = [sha(i) for i in range(10)]
    entries = sorted((s, r) for r, s in enumerate(shas))
    entries[2] = (entries[2][0], (entries[2][1] + 1) % 10)  # points at another record
    wh = write_warehouse(tmp_path / "wh", shas, unit(rng, 10, 4), index_entries=entries)
    segment = ivf.Segment(segment_over(tmp_path, shas, np.arange(10), 4))
    with pytest.raises(ivf.BuildError, match="keys.bin does not hold"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)


def test_an_index_ahead_of_the_count_is_refused(tmp_path):
    rng = np.random.default_rng(10)
    shas = [sha(i) for i in range(10)]
    wh = write_warehouse(tmp_path / "wh", shas, unit(rng, 10, 4), records=9)
    segment = ivf.Segment(segment_over(tmp_path, shas, np.arange(9), 4))
    with pytest.raises(ivf.BuildError, match="10 entries.*counts 9 records"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)


def test_a_vector_of_another_width_or_length_is_refused(tmp_path):
    rng = np.random.default_rng(11)
    shas = [sha(i) for i in range(10)]
    vectors = unit(rng, 10, 4)
    wh = write_warehouse(tmp_path / "wh", shas, vectors)
    segment = ivf.Segment(segment_over(tmp_path, shas, np.arange(10), 8))
    with pytest.raises(ivf.BuildError, match="4 wide"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2)
    vectors[4] *= 2
    wh = write_warehouse(tmp_path / "wh2", shas, vectors)
    segment = ivf.Segment(segment_over(tmp_path, shas, np.arange(10), 4, name="b.oxv"))
    with pytest.raises(ivf.BuildError, match="unit length"):
        ivf.WarehouseSource(wh, segment, segment.slot_keys(), 2).rows(slice(0, 10))


# ── the build ──


def build_from_warehouse(tmp_path, n=3000, d=16, records=4000, **kwargs):
    rng = np.random.default_rng(12)
    shas = [sha(i) for i in range(records)]
    vectors = unit(rng, records, d)
    wh = write_warehouse(tmp_path / "wh", shas, vectors)
    slot_records = rng.permutation(records)[:n]
    seg = segment_over(tmp_path, shas, slot_records, d, **kwargs)
    return wh, seg, vectors[slot_records], shas, vectors


def test_a_warehouse_build_holds_every_slot_once_in_ascending_order(tmp_path):
    wh, seg, x, _, _ = build_from_warehouse(tmp_path)
    out = tmp_path / "out"
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--chunk", 700, "--threads", 2,
               "--out-dir", out) == 0
    index = load(out / "seg.ivf.faiss")
    assert (index.ntotal, index.d, index.nlist, index.nprobe) == (3000, 16, 16, 16)
    ids = ivf.list_ids(faiss, index)
    assert all(np.all(np.diff(i) > 0) for i in ids)
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(3000))
    # The stored vectors are the warehouse's: each finds itself first, scanning every list.
    _, found = index.search(x, 1)
    assert np.mean(found[:, 0] == np.arange(3000)) > 0.99
    meta = json.loads((out / "seg.ivf.json").read_text())
    assert meta["vector_source"] == "warehouse" and meta["ntotal"] == 3000 and meta["nlist"] == 16
    assert meta["source"]["records"] == 4000 and meta["sha256"]["segment"] == ivf.sha256_file(seg)
    assert meta["sha256"]["index"] == ivf.sha256_file(out / "seg.ivf.faiss")
    assert meta["training"]["train_points"] == 3000 and meta["faiss_version"] == ivf.FAISS_VERSION
    assert not list(out.glob("*.partial"))
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--out-dir", out) == 1  # no --force


def test_nprobe_is_the_shipped_64(tmp_path):
    wh, seg, _, _, _ = build_from_warehouse(tmp_path, n=40000, records=40000, d=8)
    assert run("--segment", seg, "--warehouse", wh, "--out-dir", tmp_path / "out") == 0
    meta = json.loads((tmp_path / "out" / "seg.ivf.json").read_text())
    assert meta["nlist"] == 128 and meta["nprobe"] == 64 == load(tmp_path / "out" / "seg.ivf.faiss").nprobe


def test_the_same_inputs_build_the_same_bytes(tmp_path):
    wh, seg, _, _, _ = build_from_warehouse(tmp_path)
    for out in ("a", "b"):
        assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--out-dir", tmp_path / out) == 0
    assert ivf.sha256_file(tmp_path / "a/seg.ivf.faiss") == ivf.sha256_file(tmp_path / "b/seg.ivf.faiss")


def test_a_delta_reuses_the_base_quantizer_and_ranges(tmp_path):
    wh, seg, _, shas, vectors = build_from_warehouse(tmp_path, n=3000, records=4000)
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--out-dir", tmp_path / "base") == 0
    base_path = tmp_path / "base/seg.ivf.faiss"
    delta = segment_over(tmp_path, shas, np.arange(3990, 4000), 16, name="delta.oxv", flags=ivf.FLAG_DELTA)
    assert run("--segment", delta, "--warehouse", wh, "--base-index", base_path,
               "--out-dir", tmp_path / "delta") == 0
    base, small = load(base_path), load(tmp_path / "delta/delta.ivf.faiss")
    assert small.ntotal == 10 and small.nlist == 16
    np.testing.assert_array_equal(faiss.downcast_index(small.quantizer).reconstruct_n(0, 16),
                                  faiss.downcast_index(base.quantizer).reconstruct_n(0, 16))
    np.testing.assert_array_equal(faiss.vector_to_array(small.sq.trained), faiss.vector_to_array(base.sq.trained))
    # Same quantizer and ranges, so the delta's codes are the ones the base would hold.
    rebuilt = faiss.read_index(str(base_path))
    rebuilt.reset()
    rebuilt.add_with_ids(vectors[3990:4000], np.arange(10, dtype=np.int64))
    codes = lambda index, l: faiss.rev_swig_ptr(index.invlists.get_codes(l),
                                                index.invlists.list_size(l) * index.code_size).copy()
    for list_no in range(16):
        np.testing.assert_array_equal(codes(small, list_no), codes(rebuilt, list_no))
    meta = json.loads((tmp_path / "delta/delta.ivf.json").read_text())
    assert meta["training"]["trained"] is False and meta["sha256"]["base_index"] == ivf.sha256_file(base_path)
    assert meta["segment"]["kind"] == "delta"


def test_a_non_residual_base_codes_the_vectors_and_its_delta_inherits_it(tmp_path):
    wh, seg, x, shas, vectors = build_from_warehouse(tmp_path, n=3000, records=4000)
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--no-residual",
               "--out-dir", tmp_path / "base") == 0
    base_path = tmp_path / "base/seg.ivf.faiss"
    base = load(base_path)
    assert not base.by_residual and json.loads((tmp_path / "base/seg.ivf.json").read_text())["by_residual"] is False
    # Each code decodes to its vector alone, with no centroid added.
    sq = base.sq
    for list_no in range(16):
        ids = ivf.list_ids(faiss, base)[list_no]
        codes = list_codes(base, list_no).reshape(len(ids), base.code_size)
        if len(ids):
            decoded = sq.decode(codes)
            assert np.abs(decoded - x[ids]).max() < 0.02
    _, found = base.search(x, 1)
    assert np.mean(found[:, 0] == np.arange(3000)) > 0.99
    delta = segment_over(tmp_path, shas, np.arange(3990, 4000), 16, name="delta.oxv", flags=ivf.FLAG_DELTA)
    assert run("--segment", delta, "--warehouse", wh, "--base-index", base_path,
               "--out-dir", tmp_path / "delta") == 0
    small = load(tmp_path / "delta/delta.ivf.faiss")
    assert not small.by_residual
    np.testing.assert_array_equal(faiss.vector_to_array(small.sq.trained), faiss.vector_to_array(base.sq.trained))
    rebuilt = faiss.read_index(str(base_path))
    rebuilt.reset()
    rebuilt.add_with_ids(vectors[3990:4000], np.arange(10, dtype=np.int64))
    for list_no in range(16):
        np.testing.assert_array_equal(list_codes(small, list_no), list_codes(rebuilt, list_no))
    assert json.loads((tmp_path / "delta/delta.ivf.json").read_text())["by_residual"] is False
    with pytest.raises(ivf.BuildError, match="takes its base's encoding"):
        ivf.build(ivf.parse(["--segment", str(delta), "--warehouse", str(wh), "--base-index", str(base_path),
                             "--no-residual", "--out-dir", str(tmp_path / "d")]))


def test_a_delta_refuses_a_base_of_another_nlist_or_width(tmp_path):
    wh, seg, _, shas, _ = build_from_warehouse(tmp_path)
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--out-dir", tmp_path / "base") == 0
    base_path = tmp_path / "base/seg.ivf.faiss"
    delta = segment_over(tmp_path, shas, np.arange(3990, 4000), 16, name="delta.oxv")
    with pytest.raises(ivf.BuildError, match="nlist 16, --nlist 32"):
        ivf.build(ivf.parse(["--segment", str(delta), "--warehouse", str(wh), "--base-index", str(base_path),
                             "--nlist", "32", "--out-dir", str(tmp_path / "d")]))
    rng = np.random.default_rng(13)
    wh8 = write_warehouse(tmp_path / "wh8", shas, unit(rng, len(shas), 8))
    narrow = segment_over(tmp_path, shas, np.arange(10), 8, name="narrow.oxv")
    with pytest.raises(ivf.BuildError, match="dimension 16, the segment's is 8"):
        ivf.build(ivf.parse(["--segment", str(narrow), "--warehouse", str(wh8), "--base-index", str(base_path),
                             "--out-dir", str(tmp_path / "d")]))


def test_a_delta_names_its_base_and_refuses_another_model_s(tmp_path, capsys):
    wh, seg, _, shas, _ = build_from_warehouse(tmp_path)
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--out-dir", tmp_path / "base") == 0
    base_path = tmp_path / "base/seg.ivf.faiss"
    base_meta = json.loads((tmp_path / "base/seg.ivf.json").read_text())
    delta = segment_over(tmp_path, shas, np.arange(3990, 4000), 16, name="delta.oxv", flags=ivf.FLAG_DELTA)
    assert run("--segment", delta, "--warehouse", wh, "--base-index", base_path,
               "--out-dir", tmp_path / "delta") == 0
    meta = json.loads((tmp_path / "delta/delta.ivf.json").read_text())
    assert meta["training"]["base_segment"] == {
        "segment_id": base_meta["segment"]["segment_id"], "kind": "base",
        "to_library_version": base_meta["segment"]["to_library_version"]}
    # Built for another model's segment: refused.
    other = dict(base_meta, segment=dict(base_meta["segment"], identity_digest="ab" * 32))
    (tmp_path / "base/seg.ivf.json").write_text(json.dumps(other))
    with pytest.raises(ivf.BuildError, match="identity"):
        ivf.build(ivf.parse(["--segment", str(delta), "--warehouse", str(wh), "--base-index", str(base_path),
                             "--out-dir", str(tmp_path / "d")]))
    # No metadata to check: built, with a warning.
    (tmp_path / "base/seg.ivf.json").unlink()
    capsys.readouterr()
    assert run("--segment", delta, "--warehouse", wh, "--base-index", base_path,
               "--out-dir", tmp_path / "d2") == 0
    assert "is not checked" in capsys.readouterr().err
    assert json.loads((tmp_path / "d2/delta.ivf.json").read_text())["training"]["base_segment"] is None


def test_a_delta_without_a_base_index_trains_alone_and_warns(tmp_path, capsys):
    wh, _, _, shas, _ = build_from_warehouse(tmp_path)
    delta = segment_over(tmp_path, shas, np.arange(3000, 3600), 16, name="delta.oxv", flags=ivf.FLAG_DELTA)
    capsys.readouterr()
    assert run("--segment", delta, "--warehouse", wh, "--out-dir", tmp_path / "delta") == 0
    assert "trains on its own vectors" in capsys.readouterr().err
    meta = json.loads((tmp_path / "delta/delta.ivf.json").read_text())
    assert meta["training"]["trained"] is not False and meta["nlist"] == ivf.default_nlist(600)


def test_a_rotated_build_keeps_inner_products_and_stores_its_rotation(tmp_path):
    wh, seg, x, _, _ = build_from_warehouse(tmp_path)
    out = tmp_path / "out"
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--rotate", 7,
               "--range", "quantiles:0.001", "--out-dir", out) == 0
    index = load(out / "seg.ivf.faiss")
    matrix, nlist, crc = ivf.read_rot(out / "seg.ivf.rot", 16)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(16), atol=1e-5)
    np.testing.assert_array_equal(matrix, ivf.rotation(7, 16))
    assert nlist == 16 and crc == ivf.centroid_crc(faiss, index)
    # As the crate reads them (src/semantic/ivf/segment.rs, layout.rs): the header, and the
    # CRC-32 of the centroid bytes where they lie in the index file.
    rot = (out / "seg.ivf.rot").read_bytes()
    assert len(rot) == 24 + 4 * 16 * 16
    assert struct.unpack_from("<8sIIQ", rot) == (b"OXVROT01", 16, 16, crc)
    raw = (out / "seg.ivf.faiss").read_bytes()
    assert raw[:4] == b"IwSq" and raw[53:57] == b"IxFI"
    assert zlib.crc32(raw[98:98 + 16 * 16 * 4]) == crc
    index.nprobe = 16
    _, found = index.search(np.ascontiguousarray(x @ matrix.T), 1)
    assert np.mean(found[:, 0] == np.arange(3000)) > 0.99
    meta = json.loads((out / "seg.ivf.json").read_text())
    assert meta["rotation"] == {"file": "seg.ivf.rot", "seed": 7, "centroid_crc32": crc}
    assert meta["range"] == {"stat": "quantiles", "arg": 0.001}
    assert meta["sha256"]["rotation"] == ivf.sha256_file(out / "seg.ivf.rot")
    # Rebuilt without --rotate, the stale rotation goes.
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--out-dir", out, "--force") == 0
    assert not (out / "seg.ivf.rot").exists()
    assert json.loads((out / "seg.ivf.json").read_text())["rotation"] is None


def test_a_delta_takes_its_base_rotation(tmp_path):
    wh, seg, _, shas, vectors = build_from_warehouse(tmp_path)
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--rotate", 3,
               "--out-dir", tmp_path / "base") == 0
    base_path = tmp_path / "base/seg.ivf.faiss"
    delta = segment_over(tmp_path, shas, np.arange(3990, 4000), 16, name="delta.oxv", flags=ivf.FLAG_DELTA)
    with pytest.raises(ivf.BuildError, match="takes its base's rotation"):
        ivf.build(ivf.parse(["--segment", str(delta), "--warehouse", str(wh), "--base-index", str(base_path),
                             "--rotate", "3", "--out-dir", str(tmp_path / "d")]))
    assert run("--segment", delta, "--warehouse", wh, "--base-index", base_path,
               "--out-dir", tmp_path / "delta") == 0
    assert (tmp_path / "delta/delta.ivf.rot").read_bytes() == (tmp_path / "base/seg.ivf.rot").read_bytes()
    small = load(tmp_path / "delta/delta.ivf.faiss")
    small.nprobe = 16
    matrix = ivf.rotation(3, 16)
    _, found = small.search(np.ascontiguousarray(vectors[3990:4000] @ matrix.T), 1)
    np.testing.assert_array_equal(found[:, 0], np.arange(10))
    # A rotation whose CRC names other centroids is refused.
    other = tmp_path / "other"
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--seed", 99, "--out-dir", other) == 0
    (other / "seg.ivf.rot").write_bytes((tmp_path / "base/seg.ivf.rot").read_bytes())
    with pytest.raises(ivf.BuildError, match="belongs to another index"):
        ivf.build(ivf.parse(["--segment", str(delta), "--warehouse", str(wh), "--base-index",
                             str(other / "seg.ivf.faiss"), "--out-dir", str(tmp_path / "d2")]))


def list_codes(index, list_no):
    size = index.invlists.list_size(list_no) * index.code_size
    return faiss.rev_swig_ptr(index.invlists.get_codes(list_no), size).copy() if size else np.empty(0, np.uint8)


@pytest.mark.parametrize("codes, kind, code_size", [("sq4", faiss.IndexIVFScalarQuantizer, 32),
                                                    ("pq64", faiss.IndexIVFPQ, 64)])
def test_compact_codes_are_built_and_named(tmp_path, codes, kind, code_size):
    wh, seg, x, _, _ = build_from_warehouse(tmp_path, d=64)
    out = tmp_path / "out"
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--codes", codes, "--out-dir", out) == 0
    index = load(out / "seg.ivf.faiss")
    assert type(index) is kind and index.code_size == code_size and index.by_residual
    assert ivf.codes_of(faiss, index) == codes
    ids = ivf.list_ids(faiss, index)
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(3000))
    index.nprobe = 16
    _, found = index.search(x, 1)
    assert np.mean(found[:, 0] == np.arange(3000)) > 0.9
    meta = json.loads((out / "seg.ivf.json").read_text())
    assert meta["codes"] == codes and meta["scores_alone"] is False
    if codes == "pq64":
        assert meta["index_type"] == "IndexIVFPQ" and meta["pq"] == {"M": 64, "nbits": 8}
        assert meta["qtype"] is None and meta["range"] is None
    else:
        assert meta["qtype"] == "QT_4bit" and meta["range"] == {"stat": "minmax", "arg": 0.0}
    assert (out / "seg.ivf.faiss").read_bytes()[:4] == (b"IwPQ" if codes == "pq64" else b"IwSq")


def test_the_default_codes_are_sq8(tmp_path):
    wh, seg, _, _, _ = build_from_warehouse(tmp_path)
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--out-dir", tmp_path / "out") == 0
    meta = json.loads((tmp_path / "out/seg.ivf.json").read_text())
    assert meta["codes"] == "sq8" and meta["qtype"] == "QT_8bit" and meta["scores_alone"] is True
    assert ivf.codes_of(faiss, load(tmp_path / "out/seg.ivf.faiss")) == "sq8"


@pytest.mark.parametrize("codes", ["sq4", "pq64"])
def test_a_delta_takes_its_base_codes_and_their_training(tmp_path, codes):
    wh, seg, _, shas, vectors = build_from_warehouse(tmp_path, d=64)
    assert run("--segment", seg, "--warehouse", wh, "--nlist", 16, "--codes", codes,
               "--out-dir", tmp_path / "base") == 0
    base_path = tmp_path / "base/seg.ivf.faiss"
    delta = segment_over(tmp_path, shas, np.arange(3990, 4000), 64, name="delta.oxv", flags=ivf.FLAG_DELTA)
    assert run("--segment", delta, "--warehouse", wh, "--base-index", base_path,
               "--out-dir", tmp_path / "delta") == 0
    base, small = load(base_path), load(tmp_path / "delta/delta.ivf.faiss")
    assert ivf.codes_of(faiss, small) == codes and small.ntotal == 10
    trained = (lambda i: i.pq.centroids) if codes == "pq64" else (lambda i: i.sq.trained)
    np.testing.assert_array_equal(faiss.vector_to_array(trained(small)), faiss.vector_to_array(trained(base)))
    rebuilt = faiss.read_index(str(base_path))
    rebuilt.reset()
    rebuilt.add_with_ids(vectors[3990:4000], np.arange(10, dtype=np.int64))
    for list_no in range(16):
        np.testing.assert_array_equal(list_codes(small, list_no), list_codes(rebuilt, list_no))
    assert json.loads((tmp_path / "delta/delta.ivf.json").read_text())["codes"] == codes
    other = "sq8" if codes != "sq8" else "sq4"
    with pytest.raises(ivf.BuildError, match="a delta takes its base's"):
        ivf.build(ivf.parse(["--segment", str(delta), "--warehouse", str(wh), "--base-index", str(base_path),
                             "--codes", other, "--out-dir", str(tmp_path / "d")]))
    with pytest.raises(ivf.BuildError, match="takes its base's ranges"):
        ivf.build(ivf.parse(["--segment", str(delta), "--warehouse", str(wh), "--base-index", str(base_path),
                             "--range", "optim", "--out-dir", str(tmp_path / "d")]))


def test_pq64_refuses_ranges_and_a_width_it_cannot_split(tmp_path):
    wh, seg, _, _, _ = build_from_warehouse(tmp_path, d=64)
    with pytest.raises(ivf.BuildError, match="pq64 has none"):
        ivf.build(ivf.parse(["--segment", str(seg), "--warehouse", str(wh), "--nlist", "16", "--codes", "pq64",
                             "--range", "optim", "--out-dir", str(tmp_path / "d")]))
    wh, seg, _, _, _ = build_from_warehouse(tmp_path / "narrow", d=16)
    with pytest.raises(ivf.BuildError, match="does not divide"):
        ivf.build(ivf.parse(["--segment", str(seg), "--warehouse", str(wh), "--nlist", "16", "--codes", "pq64",
                             "--out-dir", str(tmp_path / "d")]))


def test_an_unknown_range_is_refused():
    with pytest.raises(SystemExit):
        ivf.parse(["--segment", "s.oxv", "--decode", "--range", "median"])


def test_a_decode_build_says_so(tmp_path):
    rng = np.random.default_rng(14)
    path, _ = rot_segment(tmp_path, rng, n=600)
    assert run("--segment", path, "--decode", "--out-dir", tmp_path / "out") == 0
    meta = json.loads((tmp_path / "out/rot.ivf.json").read_text())
    assert meta["vector_source"] == "decoded-oxv" and meta["nlist"] == 2 and meta["ntotal"] == 600
    assert meta["source"]["codec"] == "rot192-i8i4"


def test_another_faiss_version_is_refused(monkeypatch):
    monkeypatch.setattr(faiss, "__version__", "1.15.0")
    with pytest.raises(ivf.BuildError, match="pinned to 1.16.1"):
        ivf.require_faiss()


def test_the_default_nlist():
    assert [ivf.default_nlist(n) for n in (1, 255, 400, 100_000, 999_999, 1_000_000, 11_532_847)] == \
        [1, 1, 2, 512, 4096, 4096, 4096]
