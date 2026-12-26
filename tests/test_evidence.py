from evidence import api_equivalent_cost


def test_overhead_is_the_intercept_and_is_removed_from_the_bill():
    # 1,000 tokens of fixed overhead plus 0.5 tokens per prompt character; 100 output tokens each
    chars = [100, 200, 300, 400]
    inputs = [1000 + c // 2 for c in chars]
    out = api_equivalent_cost(inputs, chars, [100] * 4, input_usd_per_mtok=2.0, output_usd_per_mtok=10.0)
    assert round(out["overhead_tokens"]) == 1000
    assert round(out["mean_lean_input_tokens"]) == 125
    # per 1,000 calls: 125 * 2 / 1e6 * 1000 + 100 * 10 / 1e6 * 1000 = 0.25 + 1.0
    assert out["per_1000_usd"] == 1.25
    assert out["batch_per_1000_usd"] == 0.62 or out["batch_per_1000_usd"] == 0.63
