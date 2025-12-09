{
  description = "The Annotated Transformer in Haskell";

  inputs = {
    nixpkgs.follows = "haskellNix/nixpkgs-unstable";
    haskellNix.url = "github:input-output-hk/haskell.nix";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils, haskellNix }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        # Overlay to fix happy's disallowedRequisites issue
        # happy 2.1.7 depends on happy-lib which references GHC 9.10,
        # but nixpkgs sets disallowedRequisites = [ghc] on happy
        happyFixOverlay = final: prev: {
          haskell = prev.haskell // {
            packageOverrides = hfinal: hprev:
              (prev.haskell.packageOverrides or (_: _: {})) hfinal hprev // {
                happy = hprev.happy.overrideAttrs (old: {
                  disallowedRequisites = [];
                });
              };
          };
        };

        pkgs = import nixpkgs {
          inherit system;
          overlays = [ happyFixOverlay haskellNix.overlay ] ++ overlays;
          config = haskellNix.config // { allowUnfree = true; };
        };

        # Default build uses hmatrix backend
        flake = pkgs.annotated-transformer.flake {};

        # GPU build with hasktorch (requires libtorch)
        flakeGpu = pkgs.annotated-transformer-gpu.flake {};

        overlays = [ haskellNix.overlay
          (final: prev: {
            # Default CPU build with hmatrix
            annotated-transformer =
              final.haskell-nix.project' {
                src = ./.;
                supportHpack = false;
                compiler-nix-name = "ghc96";
                shell = {
                  tools = {
                    cabal = {};
                    haskell-language-server = {};
                  };
                  buildInputs = with pkgs; [
                    pkg-config
                    # BLAS/LAPACK for hmatrix
                    openblas
                    lapack
                  ];
                  withHoogle = true;
                };
                # modules = [{
                #   enableLibraryProfiling = true;
                #   enableProfiling = true;
                # }];
              };

            # Hasktorch build (CPU, with autograd)
            # Uses libtorch-bin from nixpkgs for tensor operations
            annotated-transformer-hasktorch =
              final.haskell-nix.project' {
                src = ./.;
                supportHpack = false;
                compiler-nix-name = "ghc96";
                # Enable the hasktorch cabal flag
                cabalProjectLocal = ''
                  package annotated-transformer
                    flags: +hasktorch
                '';
                shell = {
                  tools = {
                    cabal = {};
                    haskell-language-server = {};
                  };
                  buildInputs = with pkgs; [
                    pkg-config
                    # libtorch for hasktorch (CPU version)
                    libtorch-bin
                    libtorch-bin.dev
                    # libomp for libtorch_cpu.dylib
                    llvmPackages.openmp
                  ];
                  # Disable Hoogle/haddock - libtorch-bin has hardcoded RPATH to homebrew libomp
                  # which causes haddock generation to fail during nix build
                  withHoogle = false;
                  # Set up libtorch paths for hasktorch
                  shellHook = ''
                    export LIBTORCH=${pkgs.libtorch-bin}
                    export LIBTORCH_SKIP_DOWNLOAD=1
                    export LD_LIBRARY_PATH=${pkgs.libtorch-bin}/lib:${pkgs.llvmPackages.openmp}/lib:$LD_LIBRARY_PATH
                    export DYLD_LIBRARY_PATH=${pkgs.libtorch-bin}/lib:${pkgs.llvmPackages.openmp}/lib:$DYLD_LIBRARY_PATH
                    # Create cabal.project.local to enable hasktorch flag for cabal build
                    if [ ! -f cabal.project.local ] || ! grep -q "+hasktorch" cabal.project.local 2>/dev/null; then
                      echo "Creating cabal.project.local with hasktorch flag..."
                      cat > cabal.project.local << EOF
package annotated-transformer
  flags: +hasktorch
EOF
                    fi
                    echo "Hasktorch development environment"
                    echo "LIBTORCH=$LIBTORCH"
                  '';
                };
                modules = [{
                  # Configure hasktorch package for CPU
                  packages.hasktorch.flags.cuda = false;
                  packages.libtorch-ffi.flags.cuda = false;
                  packages.libtorch-ffi.flags.rocm = false;
                  packages.libtorch-ffi.flags.gcc = false;
                  # Set environment for libtorch-ffi build
                  packages.libtorch-ffi.preConfigure = ''
                    export LIBTORCH=${pkgs.libtorch-bin}
                    export LIBTORCH_SKIP_DOWNLOAD=1
                  '';
                  # Configure libtorch include and lib paths
                  # Note: libtorch-bin.dev contains headers, libtorch-bin contains libraries
                  packages.libtorch-ffi.components.library.configureFlags = [
                    "--extra-include-dirs=${pkgs.libtorch-bin.dev}/include"
                    "--extra-include-dirs=${pkgs.libtorch-bin.dev}/include/torch/csrc/api/include"
                    "--extra-lib-dirs=${pkgs.libtorch-bin}/lib"
                    "--extra-lib-dirs=${pkgs.llvmPackages.openmp}/lib"
                  ];
                  # Map libtorch system dependencies - includes openmp for libtorch_cpu.dylib
                  packages.libtorch-ffi.components.library.libs =
                    pkgs.lib.mkForce [ pkgs.libtorch-bin pkgs.llvmPackages.openmp ];
                  # Also configure hasktorch to find libomp
                  packages.hasktorch.components.library.configureFlags = [
                    "--extra-lib-dirs=${pkgs.llvmPackages.openmp}/lib"
                  ];
                  packages.hasktorch.components.library.libs =
                    pkgs.lib.mkForce [ pkgs.libtorch-bin pkgs.llvmPackages.openmp ];
                  # Set DYLD_LIBRARY_PATH for GHC during build (required for libtorch_cpu.dylib -> libomp)
                  packages.hasktorch.preBuild = ''
                    export DYLD_LIBRARY_PATH=${pkgs.llvmPackages.openmp}/lib:${pkgs.libtorch-bin}/lib:$DYLD_LIBRARY_PATH
                  '';
                }];
              };
          })
        ];
        # Hasktorch flake
        flakeHashtorch = pkgs.annotated-transformer-hasktorch.flake {};

      in flake // {
        packages = {
          default = flake.packages."annotated-transformer:exe:annotated-transformer";
          hasktorch = flakeHashtorch.packages."annotated-transformer:exe:annotated-transformer";
        };
        devShells = {
          default = flake.devShells.default // {
            withHoogle = true;
          };
          # Hasktorch development shell (CPU, with autograd)
          hasktorch = flakeHashtorch.devShells.default;
        };
      });
}
