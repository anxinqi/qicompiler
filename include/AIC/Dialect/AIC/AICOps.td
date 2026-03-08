#ifndef AIC_OPS
#define AIC_OPS

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def AIC_Dialect : Dialect {
  let name = "aic";
  let cppNamespace = "::mlir::aic";
  let summary = "AI compiler toy dialect";
  let description = [{
    A minimal dialect that models AI-focused high-level tensor ops.
  }];
}

class AIC_Op<string mnemonic, list<Trait> traits = []> :
    Op<AIC_Dialect, mnemonic, traits>;

def AIC_MatmulOp : AIC_Op<"matmul", [NoMemoryEffect]> {
  let summary = "Matrix multiplication";
  let arguments = (ins
    RankedTensorOf<[F32, F64]>:$lhs,
    RankedTensorOf<[F32, F64]>:$rhs
  );
  let results = (outs RankedTensorOf<[F32, F64]>:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
  let hasVerifier = 1;
}

def AIC_ReluOp : AIC_Op<"relu", [NoMemoryEffect]> {
  let summary = "ReLU activation";
  let arguments = (ins RankedTensorOf<[F32, F64]>:$input);
  let results = (outs RankedTensorOf<[F32, F64]>:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

#endif // AIC_OPS
