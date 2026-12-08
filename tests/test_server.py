from firewall.server import parse_parameters


def test_parse_ollama_parameters():
    text = (
        "top_k                          20\n"
        "top_p                          0.95\n"
        'stop                           "<|im_start|>"\n'
        'stop                           "<|im_end|>"\n'
        "temperature                    0.6\n"
    )
    p = parse_parameters(text)
    assert p["top_k"] == "20" and p["top_p"] == "0.95" and p["stop"] == "<|im_end|>"
    assert parse_parameters(None) == {}
