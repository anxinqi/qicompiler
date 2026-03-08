include "mlir/Pass/PassBase.td"

def AICAutoFusionPass : Pass<"aic-auto-fusion", "func::FuncOp"> {
  let summary = "Attach fusion strategy decisions for codegen as function attributes";
  let options = [
    Option<"enableFusion", "enable-fusion", "bool", "true",
           "Whether fusion candidates are enabled">,
    Option<"policy", "policy", "std::string", "\"heuristic\"",
           "Auto tune policy: heuristic or profile">
  ];
}

def AICAutoTilingPass : Pass<"aic-auto-tiling", "func::FuncOp"> {
  let summary = "Attach tiling strategy decisions for codegen as function attributes";
  let options = [
    Option<"enableTiling", "enable-tiling", "bool", "true",
           "Whether tiling candidates are enabled">,
    Option<"tileSize", "tile-size", "unsigned", "0",
           "Force tile size when non-zero">,
    Option<"policy", "policy", "std::string", "\"heuristic\"",
           "Auto tune policy: heuristic or profile">
  ];
}
