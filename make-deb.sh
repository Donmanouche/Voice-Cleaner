#!/bin/sh
# Packs the plugins from "dist" (run make-plugins.sh first) into a Debian package:
#   dist/voice-cleaner-plugins_<version>_amd64.deb
# It installs them for everyone, in /usr/lib/clap and /usr/lib/vst3.
set -e
cd "$(dirname "$0")"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)"
name="voice-cleaner-plugins"
root="$(mktemp -d)"
trap 'rm -rf "$root"' EXIT
chmod 755 "$root"
so="dist/Voice Cleaner.vst3/Contents/x86_64-linux/Voice Cleaner.so"
install -D -m 644 "dist/Voice Cleaner.clap" "$root/usr/lib/clap/Voice Cleaner.clap"
install -D -m 644 "$so" "$root/usr/lib/vst3/Voice Cleaner.vst3/Contents/x86_64-linux/Voice Cleaner.so"
install -D -m 644 README.md "$root/usr/share/doc/$name/README.md"
cat > "$root/usr/share/doc/$name/copyright" <<C
Voice Cleaner, https://github.com/Donmanouche/Voice-Cleaner
Copyright (C) 2026 Donmanouche
License: GPL-3.0-only. The full text is in /usr/share/common-licenses/GPL-3.
C
# The newest C library function used decides which systems can load the plugins.
glibc="$(objdump -T "$so" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -n 1 | cut -d_ -f2)"
mkdir "$root/DEBIAN"
cat > "$root/DEBIAN/control" <<C
Package: $name
Version: $version
Section: sound
Priority: optional
Architecture: amd64
Depends: libc6 (>= $glibc), libgcc-s1, libasound2t64 | libasound2, libgl1, libegl1, libwayland-client0, libx11-6, libx11-xcb1, libxcb1, libxkbcommon0, libxkbcommon-x11-0
Recommends: xdg-desktop-portal
Installed-Size: $(du -sk "$root/usr" | cut -f1)
Maintainer: Donmanouche <107601402+Donmanouche@users.noreply.github.com>
Homepage: https://github.com/Donmanouche/Voice-Cleaner
Description: Voice Cleaner, noise and room echo removal (VST3 and CLAP)
 Removes background noise and room echo from voices inside a music program.
 .
 The listening models are not included: the plugin reads them from your own
 copy of Waves Clarity Vx and Clarity Vx DeReverb.
C
dpkg-deb --root-owner-group --build "$root" "dist/${name}_${version}_amd64.deb"
