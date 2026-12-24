from rsi_kernel_agent.loop.method1 import build_method1_manifest


def test_method1_manifest_has_flex_and_mla_decode_arms():
    manifest = build_method1_manifest(profile='flex-smoke', include_mla_decode=True)
    assert manifest['schema_version'] == 'rsi.method1-loop.v1'
    assert {'flex_packed', 'mla_decode'} <= {x['family'] for x in manifest['arms']}
    assert all(x['submit_via'] == 'method1' for x in manifest['arms'])
    assert manifest['ready'] is False
