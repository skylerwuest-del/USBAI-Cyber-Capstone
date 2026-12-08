# Portable diagnostics toolkit

Run these tools directly from the demo folder or a USB drive. The bundle includes
`file` for file identification, `jq` for JSON, and `objdump`, `readelf`, and
`strings` for inspecting binaries. It runs offline on x86-64 Linux with glibc
2.43 or later, such as Ubuntu 26.04. It uses the host's C library.

Use these commands from this directory.

```sh
sh ./run file ./libexec/jq.real
printf '%s\n' '{"result":"ok"}' | sh ./run jq -r .result
sh ./run readelf -h ./libexec/jq.real
sha256sum -c SHA256SUMS
```

The binaries, shared libraries, and file-type database are byte-for-byte copies
from the installed capstone toolkit. See [license notices](../licenses/) and the
following Ubuntu source packages for the exact versions used.

- [GNU Binutils 2.46-3ubuntu2](https://archive.ubuntu.com/ubuntu/pool/main/b/binutils/binutils_2.46-3ubuntu2.dsc)
- [jq 1.8.1-4ubuntu2](https://snapshot.ubuntu.com/ubuntu/20261007T121500Z/pool/main/j/jq/jq_1.8.1-4ubuntu2.dsc)
- [file 5.46-5build2](https://archive.ubuntu.com/ubuntu/pool/main/f/file/file_5.46-5build2.dsc)
- [bzip2 1.0.8-6ubuntu0.1](https://archive.ubuntu.com/ubuntu/pool/main/b/bzip2/bzip2_1.0.8-6ubuntu0.1.dsc)
- [XZ Utils 5.8.3-1](https://archive.ubuntu.com/ubuntu/pool/main/x/xz-utils/xz-utils_5.8.3-1.dsc)
- [Oniguruma 6.9.10-1build1](https://archive.ubuntu.com/ubuntu/pool/main/libo/libonig/libonig_6.9.10-1build1.dsc)
- [Zstandard 1.5.7+dfsg-3](https://archive.ubuntu.com/ubuntu/pool/main/libz/libzstd/libzstd_1.5.7+dfsg-3.dsc)
- [zlib 1.3.dfsg+really1.3.1-1ubuntu3.1](https://snapshot.ubuntu.com/ubuntu/20261007T121500Z/pool/main/z/zlib/zlib_1.3.dfsg+really1.3.1-1ubuntu3.1.dsc)

Each `.dsc` lists the matching source archives in the same directory.
