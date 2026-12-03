"""Frozen sensor-input fingerprints from the Phase 2.0 Python 3.11 CI run.

Floating-point fixture rendering can differ between Python/runtime versions.
Strict replay is required by the pinned CI job, not assumed across runtimes.
"""

BASELINE_SOURCE_COMMIT = "bdd27dcd16fa15a23a28f6ef4f8daebbc8e1b33e"
BASELINE_RUN_URL = "https://github.com/volcano-code/PrintForge3D/actions/runs/47060157812"
BASELINE_PYTHON = "3.11.18"
BASELINE_INPUT_SHA256 = {
    "clean_8_views": "1effa3671c2b9a460a906493f71bd0015b967451994e3cf39ad0933b089be4ea",
    "clean_4_views": "d65d9f7d3d08b2bb8c1c5904872cbce9648f1e5c1fa9b5d69adb6978cb0e6b76",
    "clean_12_views": "853be4aff8432d9ec89b2c989148a2343f8553797eb18affa8d001ca8e2b682e",
    "missing_depth": "d3f0d9aa3fd953585b52f856abce4576d0601ce70b40e7ea84bc047e9eaec394",
    "invalid_depth": "fff19a2e72a791f8e2b3dab9b9954a21c0d4427c0136b9c4c7fb7bac9d0e6827",
    "near_outliers": "99a2f87c489a174678807f749ee74d0bce8436b16b1bf08b3cfd3278a2627533",
    "far_outliers": "b53084ead2ec5bd63decf8ea1abf7cf678f21f05b84c4b19d55a9f3c143b4deb",
    "mixed_depth": "6957f92f9306c51aed2e9e060ec1ca6bba1c024046456ec43a14968fc305c837",
    "partial_120_degrees": "459ea8f9507ae7374b064826c6cc31459038be9c0c0d0583adfa57c22cc25bf5",
    "pose_translation_25mm": "75e4a69bf32ca1acfb0c18dd97c2b9ef187f0696dfdab8b163806a6bb5185e56",
    "pose_rotation_1p5deg": "4703f46004819cea4a6ed90d28768c5360453083fa9c8d526f2c6a7f04e9069a",
    "rotation_tight_tolerance": "4703f46004819cea4a6ed90d28768c5360453083fa9c8d526f2c6a7f04e9069a",
    "rotation_loose_tolerance": "4703f46004819cea4a6ed90d28768c5360453083fa9c8d526f2c6a7f04e9069a",
    "mixed_reverse_order": "428ae0a419bdf1ff64f0a62c3de38f234e193e5b89f28391577a944197173377",
}
