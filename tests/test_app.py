"""UI smoke tests: every page must render without an exception."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class AppSmokeTests(unittest.TestCase):
    def test_all_pages_render(self) -> None:
        at = AppTest.from_file(APP, default_timeout=120).run()
        self.assertEqual(list(at.exception), [])

        for page in at.sidebar.radio[0].options:
            at.sidebar.radio[0].set_value(page).run()
            self.assertEqual(
                [e.value for e in at.exception], [], f"page failed: {page}"
            )

    def test_caption_preset_updates_prompt(self) -> None:
        at = AppTest.from_file(APP, default_timeout=120).run()
        at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[1]).run()

        preset = next(
            b for b in at.button if b.label == "Woman, blond hair, smiling"
        )
        preset.click().run()

        prompt = [c.value for c in at.code][-1]
        self.assertEqual(
            prompt, "a pencil sketch of a woman, young, blond hair, smiling"
        )
        self.assertEqual([e.value for e in at.exception], [])

    def test_generate_disabled_without_backend(self) -> None:
        from sketch_studio import pipeline

        if pipeline.text2img_ready(None):
            self.skipTest("diffusion backend installed; button is enabled")

        at = AppTest.from_file(APP, default_timeout=120).run()
        at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[1]).run()

        button = next(b for b in at.button if b.label == "Generate sketch")
        self.assertTrue(button.disabled)


if __name__ == "__main__":
    unittest.main()
