{
  description = "MotionForge — GPU-accelerated temporal video processing";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        # The Rust toolchain deliberately stays out of this shell: rustup honours
        # rust-toolchain.toml, which pins the version CI builds with.
        default = pkgs.mkShell {
          nativeBuildInputs = [
            pkgs.pkg-config
            # Points ffmpeg-sys-next's bindgen at libclang and the right headers.
            pkgs.rustPlatform.bindgenHook
          ];

          buildInputs = [ pkgs.ffmpeg pkgs.openexr ];

          shellHook = ''
            echo "motionforge dev shell — ffmpeg $(pkg-config --modversion libavcodec 2>/dev/null || echo '?') (libavcodec)"
          '';
        };
      });
    };
}
