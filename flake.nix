{
  description = "Development environment for damacy";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    codex-cli-nix.url = "github:sadjow/codex-cli-nix";
    codex-cli-nix.inputs.nixpkgs.follows = "nixpkgs";
    codex-cli-nix.inputs.flake-utils.follows = "flake-utils";
    git-hooks.url = "github:cachix/git-hooks.nix";
    git-hooks.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      codex-cli-nix,
      git-hooks,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        # Match the Dockerfile. nvCOMP 6 removed the async temp-size queries used by the decoder.
        cudaPkgs = pkgs.cudaPackages_13.override (args: {
          manifests = args.manifests // {
            nvcomp = pkgs.lib.importJSON (
              builtins.fetchurl {
                url = "https://developer.download.nvidia.com/compute/nvcomp/redist/redistrib_5.2.0.json";
                sha256 = "sha256-q3tK9za7PFbLomOoofU/d9MLw33JBz1yuUY/PkjbBzE=";
              }
            );
          };
        });
        inherit (pkgs.stdenv.hostPlatform) isLinux;
        mkShell =
          if isLinux then pkgs.mkShell.override { stdenv = cudaPkgs.backendStdenv; } else pkgs.mkShell;
        pre-commit-check = git-hooks.lib.${system}.run {
          src = ./.;
          hooks = {
            clang-format = {
              enable = true;
              types_or = pkgs.lib.mkForce [
                "c"
                "c++"
                "cuda"
              ];
            };
            gersemi = {
              enable = true;
              name = "gersemi";
              entry = "${pkgs.gersemi}/bin/gersemi -i";
              files = "(\\.cmake$|CMakeLists\\.txt$)";
              pass_filenames = true;
            };
            # ruff handles both lint and format for python; pyproject.toml
            # carries the per-project rule set.
            ruff = {
              enable = true;
            };
            ruff-format = {
              enable = true;
            };
          };
        };
      in
      {
        checks = {
          inherit pre-commit-check;
        };

        formatter = pkgs.nixfmt-tree;

        devShells.default = mkShell {
          name = "damacy";
          inherit (pre-commit-check) shellHook;

          nativeBuildInputs = with pkgs; [
            codex-cli-nix.packages.${system}.default
            cmake
            ninja
            pkg-config
            git
            clang-tools
            # clang itself (not just clang-tools) is needed for the libFuzzer
            # build under tests/fuzz/. Ships libclang_rt.fuzzer alongside.
            clang
            uv
            python311
            tokei
            ruff
            pyright
          ];

          buildInputs =
            with pkgs;
            [
              lldb
              gh
              zstd
              c-blosc
            ]
            ++ lib.optionals isLinux [
              cudaPkgs.cudatoolkit
              cudaPkgs.nvcomp
              cudaPkgs.nvcomp.static
              # libcufile is dlopen'd at runtime (see store_fs_gds.c):
              # cufile.h via CUFILE_ROOT, libcufile.so.0 via LD_LIBRARY_PATH.
              cudaPkgs.libcufile
              cudaPkgs.nsight_systems
              cudaPkgs.nsight_compute
              # libnuma is loaded at runtime via dlopen (see src/numa/numa.c);
              # only needed if you want NUMA pinning to actually do anything.
              # Kept in the devShell so multi-socket dev boxes resolve a node.
              numactl
              perf
              man-pages
              man-pages-posix
              liburing
            ];

          env = {
            UV_PROJECT_ENVIRONMENT = ".venv";
            UV_PYTHON_DOWNLOADS = "never";
            UV_PYTHON = "${pkgs.python311}/bin/python3.11";
          }
          // pkgs.lib.optionalAttrs isLinux {
            CUDA_PATH = "${cudaPkgs.cudatoolkit}";
            CUDAToolkit_ROOT = "${cudaPkgs.cudatoolkit}";
            Nvcomp_ROOT = "${cudaPkgs.nvcomp.include}";
            CUFILE_ROOT = "${cudaPkgs.libcufile.include}";
            # The packaged config enables compatibility mode on hosts without nvidia-fs.
            CUFILE_ENV_PATH_JSON = "${cudaPkgs.libcufile}/etc/cufile.json";

            # Prefer the installed NVIDIA driver over the CUDA toolkit stub.
            LD_LIBRARY_PATH =
              "/run/opengl-driver/lib:"
              + pkgs.lib.makeLibraryPath [
                cudaPkgs.cudatoolkit
                cudaPkgs.nvcomp
                cudaPkgs.libcufile
                pkgs.numactl # libnuma for src/numa
                # cuFile dlopens libmount and libudev at driver init.
                pkgs.util-linux.lib
                pkgs.systemd
                pkgs.stdenv.cc.cc.lib
                pkgs.zlib # numpy wheels dlopen libz.so.1
              ];
          };
        };
      }
    );
}
