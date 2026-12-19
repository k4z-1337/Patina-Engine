"""Verify the icon compiled into a linked x86-64 Windows patina-studio.exe."""
import argparse
import hashlib
import mmap
from pathlib import Path
import struct

ICON = Path(__file__).with_name("patina.ico")
MAX_RESOURCE_BYTES = 16 * 1024 * 1024  # Studio embeds a small mark and optional manifest.
DIRECTORY = 0x80000000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def block(data, pos, size, what):
    check(0 <= pos and pos + size <= len(data),
          f"{what} outside {len(data)} bytes (offset {pos}, size {size})")
    return data[pos:pos + size]


def read(data, pos, layout, what):
    fmt = struct.Struct("<" + layout)
    return fmt.unpack(block(data, pos, fmt.size, what))


def resources(exe):
    magic, pe = read(exe, 0, "2s58xI", "DOS header")
    check(magic == b"MZ" and pe >= 64, "missing DOS header or invalid PE offset")
    signature, machine, count, size, flags = read(exe, pe, "4sHH12xHH", "PE header")
    check(signature == b"PE\0\0" and machine == 0x8664, "expected x86-64 PE executable")
    check(flags & 0x0002 and not flags & 0x2000, "expected executable image with the DLL flag clear")
    check(1 <= count <= 96, f"invalid PE section count {count}")
    optional = block(exe, pe + 24, size, "optional header")
    kind, directories = read(optional, 0, "H106xI", "PE32+ header")
    check(kind == 0x20B and 3 <= directories <= (size - 112) // 8,
          "expected PE32+ and a resource directory entry")
    image_size, = read(optional, 56, "I", "SizeOfImage")
    rva, length = read(optional, 128, "II", "resource directory entry")
    check(rva and 16 <= length <= MAX_RESOURCE_BYTES, f"missing or invalid resources ({length} bytes)")
    check(rva + length <= image_size, "resource directory exceeds SizeOfImage")
    start = pe + 24 + size
    sections = block(exe, start, count * 40, "section table")
    offsets = []
    for virtual, address, raw_size, raw in struct.iter_unpack("<8xIIII16x", sections):
        delta = rva - address
        if 0 <= delta and delta + length <= min(virtual, raw_size):
            check(raw >= start + len(sections) and raw + raw_size <= len(exe),
                  "invalid resource section file range")
            offsets.append(raw + delta)
    check(len(offsets) == 1, "resource directory must map to exactly one backed section")
    return rva, block(exe, offsets[0], length, "resources")


def entries(data, pos, branches=True):
    named, count = read(data, pos + 12, "HH", "resource directory")
    check(not named, f"expected numeric resource IDs at {pos}")
    result = {}
    for key, child in struct.iter_unpack("<II", block(data, pos + 16, 8 * count, "entries")):
        check(key <= 0xffff and key not in result, f"invalid or duplicate resource ID {key}")
        check(bool(child & DIRECTORY) == branches, f"wrong directory depth at ID {key}")
        result[key] = child & ~DIRECTORY
    return result


def verify(exe, ico):
    reserved, kind, count = read(ico, 0, "HHH", "ICO header")
    check((reserved, kind) == (0, 1) and count, "expected a nonempty ICO")
    base, data = resources(exe)
    types = entries(data, 0)
    check(3 in types and 14 in types, "missing RT_ICON or RT_GROUP_ICON")
    images, groups = entries(data, types[3]), entries(data, types[14])
    check(groups.keys() == {1}, "expected the single icon group 1 from patina.rc")
    check(len(images) == count, f"expected {count} RT_ICON entries, found {len(images)}")

    def payload(pos, size, title):
        languages = entries(data, pos, branches=False)
        check(len(languages) == 1, f"{title} requires one language")
        language, leaf = next(iter(languages.items()))
        rva, actual, _, reserved = read(data, leaf, "IIII", title)
        check(not reserved, f"{title} has a nonzero reserved field")
        check(actual == size, f"{title} expected {size} bytes, got {actual}")
        return language, block(data, rva - base, size, title)

    language, group = payload(groups[1], 6 + 14 * count, "group 1")
    check(group[:6] == ico[:6], "icon group header differs from patina.ico")
    sides = []
    for index in range(count):
        entry = block(ico, 6 + 16 * index, 16, "ICO entry")
        meta, key = read(group, 6 + 14 * index, "12sH", "group entry")
        check(meta == entry[:12], f"frame {index} metadata differs from patina.ico")
        check(key in images, f"missing or repeated RT_ICON reference {key}")
        size, offset = read(entry, 8, "II", "ICO frame")
        check(size and offset >= 6 + 16 * count, f"invalid ICO frame {index}")
        expected = block(ico, offset, size, "ICO frame")
        lang, actual = payload(images.pop(key), size, f"RT_ICON {key}")
        check(lang == language, f"RT_ICON {key} language differs from group 1")
        check(actual == expected, f"RT_ICON {key} differs from patina.ico frame {index}")
        sides.append(entry[0] or 256)
    return sides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    try:
        with ICON.open("rb") as source:
            ico = source.read(MAX_RESOURCE_BYTES + 1)
        check(len(ico) <= MAX_RESOURCE_BYTES, "unexpectedly large Studio icon")
        with args.executable.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as exe:
                sizes = verify(exe, ico)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.executable}: {error}\n")
    print(f"{args.executable.name} x86-64 PE32+ group 1, all {len(sizes)} images {sizes} "
          f"match patina.ico (ICO SHA-256 {hashlib.sha256(ico).hexdigest()})")


if __name__ == "__main__":
    main()
