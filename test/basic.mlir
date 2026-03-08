module {
  func.func @main(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
    %0 = aic.matmul %a, %b : tensor<4x8xf32>, tensor<8x16xf32> -> tensor<4x16xf32>
    %1 = aic.relu %0 : tensor<4x16xf32> -> tensor<4x16xf32>
    return %1 : tensor<4x16xf32>
  }
}
