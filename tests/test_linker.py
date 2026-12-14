import pytest

from gluetron import LinkError, link_ttgir


MODULE = 'module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32'
HOST = (
    '#layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>\n'
    + MODULE
    + """} {
  tt.func private @stub(%ptr: !tt.ptr<f32>) -> tensor<32xf32, #layout> attributes {noinline = true} {
    %tile = arith.constant dense<0.0> : tensor<32xf32, #layout>
    tt.return %tile : tensor<32xf32, #layout>
  }
}
"""
)
DONOR = (
    '#layout = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>\n'
    + MODULE
    + """} {
  tt.func private @donor(%ptr: !tt.ptr<f32>) -> tensor<32xf32, #layout> attributes {noinline = true} {
    %tile = tt.call @helper(%ptr) : (!tt.ptr<f32>) -> tensor<32xf32, #layout>
    tt.return %tile : tensor<32xf32, #layout>
  }
  tt.func private @helper(%ptr: !tt.ptr<f32>) -> tensor<32xf32, #layout> {
    %tile = arith.constant dense<1.0> : tensor<32xf32, #layout>
    tt.return %tile : tensor<32xf32, #layout>
  }
}
"""
)


def test_link_imports_private_dependencies_and_converts_the_return_layout():
    linked = link_ttgir(HOST, DONOR, stub="stub", function="donor")
    assert "tt.call @gluetron_import_0(%ptr)" in linked
    assert "tt.call @gluetron_import_1(%ptr)" in linked
    assert "tt.func private @gluetron_import_1(" in linked
    assert "ttg.convert_layout %gluetron_return : tensor<32xf32, #gluetron_donor_layout>" in linked
    assert "noinline = true" not in linked


def test_rejects_a_mismatched_target():
    with pytest.raises(LinkError, match="incompatible module attribute ttg.target"):
        link_ttgir(HOST, DONOR.replace("cuda:90", "cuda:100"), stub="stub", function="donor")


def test_rejects_a_mismatched_shape():
    with pytest.raises(LinkError, match="incompatible ABI types"):
        link_ttgir(HOST, DONOR.replace("32xf32", "64xf32"), stub="stub", function="donor")


def test_preserves_the_donor_cluster_mode():
    host = HOST.replace('"ttg.num-ctas" = 1', '"ttg.num-ctas" = 2')
    donor = DONOR.replace('"ttg.num-ctas" = 1', '"ttg.num-ctas" = 2')
    host = host.replace(' "ttg.threads-per-warp" = 32 : i32', ' "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = false')
    donor = donor.replace(' "ttg.threads-per-warp" = 32 : i32', ' "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true')
    linked = link_ttgir(host, donor, stub="stub", function="donor")
    assert linked.count('"ttng.two-ctas"') == 1
    assert '"ttng.two-ctas" = true' in linked
