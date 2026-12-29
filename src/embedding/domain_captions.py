"""Select English descriptions by cosine against the pinned SigLIP2 text tower.

These finite visual vocabularies describe individual images. They are not free-form
generations or estimates of a clinical condition, an action sequence or a location.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from src import PROJECT_ROOT

MODEL_ID = "f0eb28f4eb20d306"
_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
_ROOT = (
    PROJECT_ROOT
    / "models/huggingface/models--google--siglip2-base-patch16-224/snapshots"
    / _REVISION
)
# checksums/runtime-assets.sha256. The NumPy operations below are specific to this snapshot.
_WEIGHTS = "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"
_TOKENIZER = "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"
_DIM = 768

_LHE = (
    "The image shows a shiny silver tool against a red surface.",
    "The image shows a white tool against a red surface.",
    "The image shows a long dark tool against a pink surface.",
    "The image shows several metal tools seen from above.",
    "The image shows a thin curved wire against a pink background.",
    "The image shows a pink surface with fine red lines.",
    "The image shows a smooth brown surface.",
    "The image shows soft yellow and orange folds.",
    "The image shows a pink and yellow surface.",
    "The image shows a wet dark red surface.",
    "The image shows a rough red and white texture.",
    "The image shows a dark patch between pink folds.",
    "The image shows a hazy view with bright reflections.",
    "The image shows a blurred close-up with dark red shapes.",
    "The image shows a white glare covering most of the view.",
    "The image shows a nearly black image.",
    "The image shows white text on a black screen.",
    "The image shows a metal instrument against a pink surface.",
    "The image shows a silver instrument in the foreground.",
    "The image shows a sharp metal tip against an orange background.",
    "The image shows a dark instrument emerging from the side.",
    "The image shows a bright tip in a hazy close-up.",
    "The image shows a thin wire in a close-up.",
    "The image shows a dark tool pointing towards the center.",
    "The image shows a long tool in a cloudy view.",
    "The image shows a dark red and yellow background.",
    "The image shows a metal tool close to a light surface.",
)

_UNDERWATER = (
    "The image shows a school of small fish in open water.",
    "The image shows fish near a coral reef.",
    "The image shows a single fish in open water.",
    "The image shows a large fish in close-up.",
    "The image shows a striped fish.",
    "The image shows a bright yellow fish.",
    "The image shows a fish near the sandy seabed.",
    "The image shows a sea turtle.",
    "The image shows a large ray.",
    "The image shows a shark.",
    "The image shows a jellyfish.",
    "The image shows an octopus.",
    "The image shows a crab.",
    "The image shows a shrimp.",
    "The image shows a colorful sea slug.",
    "The image shows a sea anemone.",
    "The image shows a sea star.",
    "The image shows a spiny sea urchin.",
    "The image shows a scuba diver.",
    "The image shows a stream of air bubbles.",
    "The image shows underwater kelp.",
    "The image shows sea grass.",
    "The image shows branching coral.",
    "The image shows a close-up of coral.",
    "The image shows a coral reef below blue water.",
    "The image shows a rocky slope underwater.",
    "The image shows rocks on the seabed.",
    "The image shows the sandy bottom of the sea.",
    "The image shows sunlight on the water surface.",
    "The image shows open blue water.",
    "The image shows particles floating in dark water.",
    "The image shows a hazy view of the seabed.",
    "The image shows murky water.",
    "The image shows an almost black image.",
)

FINGERPRINT = hashlib.sha256(
    "\n".join(
        ("siglip2-domain-v1", MODEL_ID, _REVISION, _WEIGHTS, _TOKENIZER, *_LHE, "mvk", *_UNDERWATER)
    ).encode()
).hexdigest()[:16]

_V3C = (
    "The image shows a completely black screen.",
    "The image shows a nearly white screen.",
    "The image shows an out-of-focus view of colored lights.",
    "The image shows a dark silhouette against a bright background.",
    "The image shows a title card with white text on a black background.",
    "The image shows a title card with dark text on a light background.",
    "The image shows a colorful title graphic.",
    "The image shows lines of closing credits.",
    "The image shows a logo on a plain background.",
    "The image shows text over a photograph.",
    "The image shows an illustrated poster.",
    "The image shows a page of printed text.",
    "The image shows a map with marked routes.",
    "The image shows a chart or diagram.",
    "The image shows a computer desktop with open windows.",
    "The image shows a presentation slide.",
    "The image shows a video game scene.",
    "The image shows a cartoon character.",
    "The image shows a drawing in black and white.",
    "The image shows an abstract pattern of colors and shapes.",
    "The image shows a grid of photographs.",
    "The image shows a black and white photograph of people.",
    "The image shows a close-up of a person's face.",
    "The image shows a close-up of a person's eyes.",
    "The image shows a man looking at the camera.",
    "The image shows a woman looking at the camera.",
    "The image shows a smiling person outdoors.",
    "The image shows a person wearing glasses.",
    "The image shows a person wearing a hat.",
    "The image shows a person wearing a helmet.",
    "The image shows a child playing indoors.",
    "The image shows a baby being held.",
    "The image shows a group of children outside.",
    "The image shows two people talking.",
    "The image shows people sitting around a table.",
    "The image shows a group of people posing together.",
    "The image shows a couple standing together.",
    "The image shows a person speaking into a microphone.",
    "The image shows a person seated in an interview.",
    "The image shows a presenter standing by a screen.",
    "The image shows a performer on stage.",
    "The image shows an audience in rows of seats.",
    "The image shows a crowd at a concert.",
    "The image shows a singer holding a microphone.",
    "The image shows musicians performing together.",
    "The image shows a musician playing a string instrument.",
    "The image shows a musician playing a wind instrument.",
    "The image shows a person playing the guitar.",
    "The image shows a piano keyboard.",
    "The image shows a drummer playing a drum kit.",
    "The image shows people dancing.",
    "The image shows a wedding ceremony.",
    "The image shows people eating together.",
    "The image shows a person cooking in a kitchen.",
    "The image shows a close-up of food on a plate.",
    "The image shows a cup or glass on a table.",
    "The image shows hands preparing food.",
    "The image shows hands holding a small object.",
    "The image shows a person writing on paper.",
    "The image shows a person drawing or painting.",
    "The image shows a close-up of a camera.",
    "The image shows a person taking a photograph.",
    "The image shows a person using a smartphone.",
    "The image shows a person typing at a computer.",
    "The image shows a desk with a laptop.",
    "The image shows a classroom with students.",
    "The image shows people working in an office.",
    "The image shows a living room with a sofa.",
    "The image shows the inside of a kitchen.",
    "The image shows the inside of a bedroom.",
    "The image shows the interior of a large hall.",
    "The image shows rows of products in a shop.",
    "The image shows a workshop with tools.",
    "The image shows a machine with moving parts.",
    "The image shows a construction site.",
    "The image shows a close-up of a piece of clothing.",
    "The image shows a table covered with objects.",
    "The image shows a room lit by a window.",
    "The image shows an empty hallway.",
    "The image shows a city skyline with tall buildings.",
    "The image shows an aerial view of a town.",
    "The image shows a street lined with buildings.",
    "The image shows a busy street with pedestrians.",
    "The image shows a crowd gathered outdoors.",
    "The image shows a road with moving cars.",
    "The image shows a close-up of a car.",
    "The image shows the view through a car windshield.",
    "The image shows a person driving a car.",
    "The image shows a bicycle on a road.",
    "The image shows a motorcycle on the street.",
    "The image shows a train at a station.",
    "The image shows an airplane in the sky.",
    "The image shows a boat on the water.",
    "The image shows a harbor with several boats.",
    "The image shows a bridge over water.",
    "The image shows a road winding through the countryside.",
    "The image shows houses along a residential street.",
    "The image shows a tall tower or monument.",
    "The image shows an old stone building.",
    "The image shows the outside of a house.",
    "The image shows a city street lit up at night.",
    "The image shows a brightly lit sign.",
    "The image shows fireworks in the night sky.",
    "The image shows flames and smoke.",
    "The image shows a mountain landscape.",
    "The image shows snow-covered hills.",
    "The image shows a trail through a forest.",
    "The image shows tall trees against the sky.",
    "The image shows a green field in the countryside.",
    "The image shows a close-up of flowers.",
    "The image shows a close-up of green leaves.",
    "The image shows clouds in a blue sky.",
    "The image shows a sunset near the horizon.",
    "The image shows ocean waves breaking on the shore.",
    "The image shows a sandy beach.",
    "The image shows a rocky coastline.",
    "The image shows a river flowing between trees.",
    "The image shows a waterfall.",
    "The image shows a lake surrounded by hills.",
    "The image shows an underwater view of fish.",
    "The image shows a dog outdoors.",
    "The image shows a cat resting.",
    "The image shows a bird perched on a branch.",
    "The image shows a flock of birds in flight.",
    "The image shows a horse in a field.",
    "The image shows a close-up of an insect.",
    "The image shows a herd of animals in a field.",
    "The image shows a person walking along a path.",
    "The image shows a person hiking in the mountains.",
    "The image shows a runner outdoors.",
    "The image shows a cyclist riding on a trail.",
    "The image shows a skateboarder performing a trick.",
    "The image shows a surfer riding a wave.",
    "The image shows a skier on a snowy slope.",
    "The image shows a person swimming in a pool.",
    "The image shows players on a soccer field.",
    "The image shows players on a basketball court.",
    "The image shows a player on a tennis court.",
    "The image shows a crowd in a sports stadium.",
    "The image shows a person exercising indoors.",
    "The image shows a person climbing a rock face.",
    "The image shows people gathered around a campfire.",
    "The image shows a tent in an outdoor setting.",
    "The image shows a person standing beside water.",
    "The image shows a dim room with stage lighting.",
    "The image shows a close-up of a surface with little detail.",
)

V3C_FINGERPRINT = hashlib.sha256(
    "\n".join(("siglip2-v3c-v1", MODEL_ID, _REVISION, _WEIGHTS, _TOKENIZER, *_V3C)).encode()
).hexdigest()[:16]

# Match with detailed prompts, but avoid turning the inferred activity, role,
# gaze or setting into a fact about a single frame. These edits affect V2 only.
_V3C_VISIBLE = {
    "a completely black screen": "a black screen",
    "lines of closing credits": "lines of text",
    "a logo on a plain background": "a logo",
    "a map with marked routes": "a map",
    "a black and white photograph of people": "people in black and white",
    "a close-up of a person's eyes": "a close-up of eyes",
    "a man looking at the camera": "a man in the foreground",
    "a woman looking at the camera": "a woman in the foreground",
    "a smiling person outdoors": "a smiling person",
    "a child playing indoors": "a child indoors",
    "a baby being held": "a baby",
    "a group of children outside": "a group of children",
    "two people talking": "two people",
    "a group of people posing together": "a group of people",
    "a couple standing together": "two people together",
    "a person speaking into a microphone": "a person with a microphone",
    "a person seated in an interview": "a seated person",
    "a presenter standing by a screen": "a person near a screen",
    "a performer on stage": "a person on stage",
    "an audience in rows of seats": "a seated audience",
    "a crowd at a concert": "a crowd",
    "a singer holding a microphone": "a performer with a microphone",
    "a musician playing a string instrument": "a string instrument",
    "a musician playing a wind instrument": "a wind instrument",
    "a person playing the guitar": "a person with a guitar",
    "a drummer playing a drum kit": "a drum kit",
    "a wedding ceremony": "a wedding scene",
    "a person cooking in a kitchen": "a person in a kitchen",
    "a close-up of food on a plate": "food on a plate",
    "hands preparing food": "hands near food",
    "a person taking a photograph": "a person with a camera",
    "a person using a smartphone": "a smartphone",
    "a person typing at a computer": "a person at a computer",
    "a classroom with students": "a classroom",
    "people working in an office": "people in an office",
    "a machine with moving parts": "machinery",
    "a close-up of a piece of clothing": "clothing",
    "an empty hallway": "a hallway",
    "a busy street with pedestrians": "a street with people",
    "a road with moving cars": "cars on a road",
    "a close-up of a car": "a car",
    "a person driving a car": "a person inside a car",
    "a bicycle on a road": "a bicycle",
    "a motorcycle on the street": "a motorcycle",
    "a train at a station": "a train",
    "a harbor with several boats": "boats",
    "a trail through a forest": "a path among trees",
    "snow-covered hills": "a snowy landscape",
    "a sunset near the horizon": "a warm glow in the sky",
    "a river flowing between trees": "water near trees",
    "a lake surrounded by hills": "water near hills",
    "a dog outdoors": "a dog",
    "a cat resting": "a cat",
    "a bird perched on a branch": "a bird",
    "a horse in a field": "a horse",
    "a person walking along a path": "a person on a path",
    "a person hiking in the mountains": "a person in the mountains",
    "a runner outdoors": "a runner",
    "a cyclist riding on a trail": "a cyclist",
    "a skateboarder performing a trick": "a skateboarder",
    "a surfer riding a wave": "a surfer",
    "a person climbing a rock face": "a person on rocks",
    "a person standing beside water": "a person near water",
}

_V3C_EXTRA = (
    "white letters on a dark background",
    "a line of subtitles",
    "a transparent text overlay",
    "a graphic with large lettering",
    "a handwritten note",
    "a page in a book",
    "a website",
    "a screen with computer code",
    "an animated character",
    "an illustration of a person",
    "a drawing of a face",
    "a brightly colored painting",
    "a black and white scene",
    "a blurred view in black and white",
    "a face in shadow",
    "a blurry close-up",
    "a dark scene with a few lights",
    "a bright light in the dark",
    "colored stage lights",
    "colored light streaks",
    "a bright reflection",
    "a close-up of a hand",
    "a person's legs",
    "a pair of shoes",
    "a person seen from behind",
    "a man with a beard",
    "a person wearing sunglasses",
    "a man wearing a suit",
    "a woman with long hair",
    "a person wearing a face mask",
    "a person wearing headphones",
    "a person in profile",
    "a person in a dark room",
    "a child outdoors",
    "a person holding up an object",
    "people in a room",
    "a group of people outdoors",
    "people on a stage",
    "a person in front of a microphone",
    "a person facing an audience",
    "a musician at a keyboard",
    "a keyboard instrument",
    "a saxophone",
    "a violin",
    "a person holding a musical instrument",
    "audio equipment and cables",
    "a record sleeve",
    "shelves with books",
    "a chair",
    "a staircase",
    "a doorway",
    "a window",
    "a lamp",
    "a wall with pictures",
    "the interior of a building",
    "a building with large windows",
    "buildings seen from the street",
    "a fence",
    "a bowl of food",
    "a close-up of food",
    "fruit",
    "a cooking pot",
    "a bottle",
    "a hand holding a tool",
    "a tool on a workbench",
    "wires and electronic components",
    "a curved metal surface",
    "a wheel",
    "a truck",
    "a bus",
    "the inside of a vehicle",
    "a view from a boat",
    "a water sport",
    "a windsurfer",
    "a paraglider",
    "a person on a bicycle",
    "a person on a skateboard",
    "people on a sports field",
    "a diver underwater",
    "blue water seen from underwater",
    "the surface of water",
    "water splashing",
    "a grassy field",
    "grass on the ground",
    "a dirt path",
    "a road through trees",
    "an open road",
    "trees in a forest",
    "a garden",
    "a wooded hillside",
    "a distant skyline",
    "a cloudy sky",
    "a hazy landscape",
    "a rocky landscape",
    "rocks near water",
    "a sandy landscape",
    "a tree trunk",
    "a lizard",
    "a wild animal",
    "a fish",
    "a small bird",
    "a close-up of an animal",
)

_V3C_V2_PROMPTS = _V3C + tuple(f"The image shows {detail}." for detail in _V3C_EXTRA)
_V3C_LABELS = {f"The image shows {k}.": f"The image shows {v}." for k, v in _V3C_VISIBLE.items()}
_V3C_V2_LABELS = tuple(_V3C_LABELS.get(prompt, prompt) for prompt in _V3C_V2_PROMPTS)
V3C_V2_FINGERPRINT = hashlib.sha256(
    "\n".join(("siglip2-v3c-v2", V3C_FINGERPRINT, *_V3C_V2_PROMPTS, *_V3C_V2_LABELS)).encode()
).hexdigest()[:16]

_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _verified(path: Path, stamp: tuple[int, int], digest: str) -> None:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected local SigLIP2 asset digest")


def _assets() -> tuple[Path, Path]:
    weights = _ROOT / "model.safetensors"
    tokenizer = _ROOT / "tokenizer.json"
    for path, digest in ((weights, _WEIGHTS), (tokenizer, _TOKENIZER)):
        if not path.is_file() or not path.resolve().is_relative_to(PROJECT_ROOT / "models"):
            raise ValueError("The local SigLIP2 snapshot is unavailable")
        stat = path.stat()
        _verified(path, (stat.st_size, stat.st_mtime_ns), digest)
    return weights, tokenizer


def _encode(net: Any, ids: list[int]) -> np.ndarray:
    """FP32, single sequence, full attention and pooled last token for SigLIP2 B/16."""

    def weight(key: str) -> np.ndarray:
        return net.get_tensor("text_model." + key)

    def linear(name: str, values: np.ndarray) -> np.ndarray:
        return values @ weight(name + ".weight").T + weight(name + ".bias")

    def norm(name: str, values: np.ndarray) -> np.ndarray:
        centered = values - values.mean(axis=-1, keepdims=True)
        spread = np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-6)
        return centered / spread * weight(name + ".weight") + weight(name + ".bias")

    if len(ids) != 64 or 1 not in ids:
        raise ValueError("Expected a complete 64-token SigLIP2 sequence")
    # Read only the required rows of the 256,000-token table.
    table = net.get_slice("text_model.embeddings.token_embedding.weight")
    x = np.concatenate([table[i : i + 1] for i in ids])
    x += weight("embeddings.position_embedding.weight")
    for index in range(12):
        layer = f"encoder.layers.{index}"
        attention = layer + ".self_attn"
        y = norm(layer + ".layer_norm1", x)
        q, k, v = (
            linear(attention + "." + name + "_proj", y).reshape(64, 12, 64).transpose(1, 0, 2)
            for name in "qkv"
        )
        logits = q @ k.transpose(0, 2, 1) / 8
        prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        x += linear(attention + ".out_proj", (prob @ v).transpose(1, 0, 2).reshape(64, _DIM))
        y = linear(layer + ".mlp.fc1", norm(layer + ".layer_norm2", x))
        y = 0.5 * y * (1 + np.tanh(0.7978845608 * (y + 0.044715 * y * y * y)))
        x += linear(layer + ".mlp.fc2", y)
    return linear("head", norm("final_layer_norm", x)[-1])


def _text_vectors(sentences: tuple[str, ...]) -> np.ndarray:
    try:
        from safetensors import safe_open
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError("Use the local competition runtime for SigLIP2 text encoding") from error
    weights, tokenizer_path = _assets()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")
    tokens = [tokenizer.encode(text).ids for text in sentences]
    del tokenizer
    with safe_open(str(weights), framework="numpy") as net:
        return np.stack([_encode(net, row) for row in tokens])


def _unit(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[1] != _DIM or matrix.dtype.kind != "f":
        raise ValueError("Expected a floating point matrix with 768 columns")
    values = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Expected finite, nonzero SigLIP2 vectors")
    return values / norms


@lru_cache(maxsize=4)
def _bank(
    sentences: tuple[str, ...], labels: tuple[str, ...] | None = None
) -> Callable[[np.ndarray], list[str]]:
    if labels is None:
        labels = sentences
    if len(labels) != len(sentences):
        raise ValueError("Misaligned caption labels")
    vectors = _unit(_text_vectors(sentences))
    if len(vectors) != len(sentences):
        raise ValueError("Misaligned SigLIP2 text embeddings")

    def select(matrix: np.ndarray) -> list[str]:
        if (
            not isinstance(matrix, np.ndarray)
            or matrix.ndim != 2
            or matrix.shape[1] != _DIM
            or matrix.dtype.kind != "f"
        ):
            raise ValueError("Expected a floating point matrix with 768 columns")
        result = []
        for start in range(0, len(matrix), 1024):
            scores = _unit(matrix[start : start + 1024]) @ vectors.T
            result.extend(labels[i] for i in scores.argmax(axis=1))
        return result

    return select


def build_bank(batch_id: str) -> Callable[[np.ndarray], list[str]]:
    """Load the matching local text bank once. MVK1 and MVK2 share the same encoder output."""
    banks = {"vbs-lhe": _LHE, "vbs-mvk1": _UNDERWATER, "vbs-mvk2": _UNDERWATER, "vbs-v3c": _V3C}
    if batch_id not in banks:
        raise ValueError("Expected LHE, MVK1, MVK2 or V3C")
    with _LOCK:
        return _bank(banks[batch_id])


def v3c_v2_supports(matches: Callable[[str], bool]) -> bool:
    """Test the searchable V2 labels without loading the encoder or computing vectors."""
    return any(matches(label) for label in _V3C_V2_LABELS)


def build_v3c_v2_bank() -> Callable[[np.ndarray], list[str]]:
    """Build the opt-in V3C bank for a separate, versioned caption index."""
    with _LOCK:
        return _bank(_V3C_V2_PROMPTS, _V3C_V2_LABELS)
