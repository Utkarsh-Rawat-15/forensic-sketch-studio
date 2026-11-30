import unittest

from PIL import Image

from sketch_studio import captions, pipeline, sketch


class CaptionTests(unittest.TestCase):
    def test_default_caption_matches_training_format(self):
        caption = captions.build_caption(captions.DEFAULTS)
        self.assertEqual(
            caption, "a pencil sketch of a man, young, black hair, clean shaven"
        )

    def test_woman_never_clean_shaven(self):
        values = {**captions.DEFAULTS, "Male": 0, "Black_Hair": 0, "Blond_Hair": 1}
        self.assertEqual(
            captions.build_caption(values),
            "a pencil sketch of a woman, young, blond hair",
        )

    def test_random_values_have_one_hair_colour(self):
        import random

        rng = random.Random(7)
        for _ in range(50):
            values = captions.random_values(rng)
            hairs = [
                values["Bald"], values["Black_Hair"], values["Blond_Hair"],
                values["Brown_Hair"], values["Gray_Hair"],
            ]
            self.assertEqual(sum(hairs), 1)


class SketchTests(unittest.TestCase):
    def test_opencv_sketch_shape_and_mode(self):
        image = Image.new("RGB", (300, 200), (140, 120, 110))
        out = sketch.opencv_sketch(image, size=256)
        self.assertEqual(out.size, (256, 256))
        self.assertEqual(out.mode, "L")

    def test_opencv_sketch_preserves_structure(self):
        image = Image.new("RGB", (128, 128), "white")
        image.paste((0, 0, 0), (32, 32, 96, 96))
        out = sketch.opencv_sketch(image, size=128, smoothness=9)
        pixels = out.load()
        self.assertLess(pixels[64, 64], pixels[5, 5])


class EnvironmentTests(unittest.TestCase):
    def test_environment_shape(self):
        env = pipeline.environment()
        for key in ("torch", "transformers", "diffusers", "device", "gpu"):
            self.assertIn(key, env)
        self.assertIsInstance(env["device"], str)

    def test_missing_lora_is_not_ready(self):
        self.assertFalse(pipeline.lora_ready("does/not/exist"))


if __name__ == "__main__":
    unittest.main()
