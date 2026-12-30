set -eu
cd tools
wget -q -O tectonic.tgz https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-x86_64-unknown-linux-gnu.tar.gz
echo "1a715688baf591e650c8aeb160ae934e181685eecbb38b317de30b269ac5d606  tectonic.tgz" | sha256sum --check
tar xzf tectonic.tgz tectonic
./tectonic --version
