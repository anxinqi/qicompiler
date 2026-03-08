#include "AIC/CAPI/Compiler.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

void printUsage() {
  llvm::errs() << "Usage: aic-compile [--backend=interp|native|aot] [--auto-fusion=on|off] "
                  "[--auto-tiling=on|off] [--tile-size=N] [--auto-policy=heuristic|profile] "
                  "[--profile-warmup=N] [--profile-iters=N] <input.mlir> <output>\n";
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM initLLVM(argc, argv);

  aic_compile_options_t options{};
  options.backend = AIC_BACKEND_INTERP;
  options.enable_fusion = 1;
  options.enable_tiling = 1;
  options.tile_size = 0;
  options.auto_policy = AIC_AUTO_POLICY_HEURISTIC;
  options.profile_warmup = 5;
  options.profile_iters = 30;

  std::vector<std::string> pos;
  for (int i = 1; i < argc; ++i) {
    llvm::StringRef arg(argv[i]);
    if (arg.starts_with("--backend=")) {
      llvm::StringRef v = arg.drop_front(std::strlen("--backend="));
      if (v == "interp")
        options.backend = AIC_BACKEND_INTERP;
      else if (v == "native" || v == "aot")
        options.backend = AIC_BACKEND_NATIVE;
      else {
        printUsage();
        return 1;
      }
      continue;
    }
    if (arg.starts_with("--auto-fusion=")) {
      llvm::StringRef v = arg.drop_front(std::strlen("--auto-fusion="));
      if (v == "on")
        options.enable_fusion = 1;
      else if (v == "off")
        options.enable_fusion = 0;
      else {
        printUsage();
        return 1;
      }
      continue;
    }
    if (arg.starts_with("--auto-tiling=")) {
      llvm::StringRef v = arg.drop_front(std::strlen("--auto-tiling="));
      if (v == "on")
        options.enable_tiling = 1;
      else if (v == "off")
        options.enable_tiling = 0;
      else {
        printUsage();
        return 1;
      }
      continue;
    }
    if (arg.starts_with("--tile-size=")) {
      uint32_t tileSize = 0;
      if (arg.drop_front(std::strlen("--tile-size=")).getAsInteger(10, tileSize) ||
          tileSize == 0) {
        printUsage();
        return 1;
      }
      options.tile_size = tileSize;
      continue;
    }
    if (arg.starts_with("--auto-policy=")) {
      llvm::StringRef v = arg.drop_front(std::strlen("--auto-policy="));
      if (v == "heuristic")
        options.auto_policy = AIC_AUTO_POLICY_HEURISTIC;
      else if (v == "profile")
        options.auto_policy = AIC_AUTO_POLICY_PROFILE;
      else {
        printUsage();
        return 1;
      }
      continue;
    }
    if (arg.starts_with("--profile-warmup=")) {
      uint32_t warmup = 0;
      if (arg.drop_front(std::strlen("--profile-warmup="))
              .getAsInteger(10, warmup)) {
        printUsage();
        return 1;
      }
      options.profile_warmup = warmup;
      continue;
    }
    if (arg.starts_with("--profile-iters=")) {
      uint32_t iters = 0;
      if (arg.drop_front(std::strlen("--profile-iters=")).getAsInteger(10, iters) ||
          iters == 0) {
        printUsage();
        return 1;
      }
      options.profile_iters = iters;
      continue;
    }
    pos.emplace_back(argv[i]);
  }

  if (pos.size() != 2) {
    printUsage();
    return 1;
  }

  aic_compiler_t *compiler = aic_compiler_create();
  if (!compiler) {
    llvm::errs() << "failed to create compiler\n";
    return 1;
  }

  int rc = aic_compile_from_file(compiler, pos[0].c_str(), pos[1].c_str(), &options);
  if (rc != 0) {
    llvm::errs() << aic_compiler_last_error(compiler) << "\n";
    aic_compiler_destroy(compiler);
    return 1;
  }

  llvm::outs() << "compiled(" << (options.backend == AIC_BACKEND_INTERP ? "interp" : "native")
               << "): " << pos[0] << " -> " << pos[1] << "\n";
  aic_compiler_destroy(compiler);
  return 0;
}
