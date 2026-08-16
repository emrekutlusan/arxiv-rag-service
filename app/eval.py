"""Retrieval evaluation: recall@k.

WHY recall@k: checks whether the correct source paper appears in the top-k
retrieved chunks. Fast, deterministic, needs no LLM judge — it isolates
retrieval quality from generation quality.

HOW GROUND TRUTH WAS ASSIGNED (read this before trusting the numbers):
  - Queries are SYNTHETIC: authored by hand after reading each abstract.
  - Ground truth is assigned BY CONSTRUCTION: each query targets one paper,
    identified by its unique arXiv id — this is the single gold label.
  - This is NOT independent human relevance judgement. Because the query
    author knows the answer, there is an unavoidable authoring bias even
    with the anti-leakage rules below. An unbiased benchmark would need
    third-party annotators or held-out natural user queries, which we
    don't have here. Treat these numbers as an internal sanity check on
    retrieval difficulty, not a published benchmark.

DIFFICULTY DESIGN (so the score is not trivially 1.00 like the old 5-query set):
  Type A  paraphrase          — restate the contribution in different words.
  Type B  terminology-shift   — swap key domain terms for synonyms that do
                                NOT appear in the abstract (e.g. "self-driving"
                                for "autonomous driving", "point cloud" for
                                "LiDAR"). This stresses embedding retrieval
                                rather than lexical overlap.
  Type C  no-answer           — topics absent from the 21-paper corpus. No
                                correct paper exists; excluded from recall and
                                reported separately as a score-threshold check.
  Anti-leakage: queries never contain the paper title tokens or method
  acronym (ViTBIS, SegNeXt, EfficientPS, DS-Net, Vicinity, ...).
"""
from __future__ import annotations

from app.engine import RAGEngine

# (query, gold arXiv id). Gold id is a unique substring guaranteed to appear
# in the stored `source` field ("Title [arxivid]").
ANSWERABLE: list[tuple[str, str]] = [
    # -- Type A: paraphrase (one per paper) --
    ("Which method cuts the quadratic cost of self-attention so a transformer can process high-resolution images by concentrating on nearby locations?", "2206.10552"),
    ("Which architecture argues that convolutional attention captures context more efficiently than the self-attention used in transformer segmentation models?", "2209.08575"),
    ("A network that splits feature maps with 1x1, 3x3 and 5x5 convolutions and merges them before transformer blocks for medical image segmentation.", "2201.05920"),
    ("How can organ and tumor boundaries be exploited to improve automated delineation from abdominal CT volumes?", "1909.06684"),
    ("A survey of how foundation models such as SAM, CLIP and diffusion models are reshaping image segmentation.", "2408.12957"),
    ("A two-stage approach that decouples class detection from class-agnostic masks to avoid catastrophic forgetting when learning new segmentation classes over time.", "2508.05065"),
    ("An unsupervised method that learns dense semantic representations by contrasting mid-level object mask proposals.", "2102.06191"),
    ("A real-time panoptic model that trades backbone capacity for multi-scale extraction and fuses scales with a pyramid.", "2203.07908"),
    ("A learnable layer that selects optimal frequency-domain filters per image to boost any downstream vision network.", "2010.01177"),
    ("How can the object of interest be automatically separated in photographs that use a shallow focus effect?", "1302.3900"),
    ("The winning entry of a 2022 robustness challenge that trained one segmentation model across nine datasets in a unified label space.", "2210.12852"),
    ("A tri-level attention design built on DeepLabv3+ for segmenting small objects in satellite imagery.", "2310.06848"),
    ("A method that bridges high-level semantic features and low-level spatial detail using patch-based attention for aerial image segmentation.", "1911.08877"),
    ("A vision transformer for medical image super-resolution fine-tuned with a segmentation-based perceptual loss.", "2302.11184"),
    ("A framework that lets one segmentation model work across MRI and CT without per-modality retraining, using vision transformers.", "2310.05572"),
    ("A query-based solution that represents both semantic and instance targets as queries to segment every pixel across video frames.", "2306.06753"),
    ("Using a promptable segmentation foundation model to separate crops from weeds in a hierarchical agricultural challenge.", "2309.13578"),
    ("An efficient panoptic architecture with a shared backbone and a new semantic head for scene understanding by mobile robots.", "2004.02307"),
    ("An efficient top-down architecture tailored to the geometry of laser range data for unified point-cloud scene labeling.", "2102.08009"),
    ("A method that groups points into instances via a learned shifting operation for unified 3D object-and-scene labeling.", "2011.11964"),
    ("A hybrid pipeline that pairs a semantic network with a classical geometric point-grouping algorithm for 3D scene labeling on SemanticKITTI.", "2108.09522"),

    # -- Type B: terminology-shift (synonyms not in the abstract) --
    ("How do you keep a picture-understanding transformer affordable on very large images without the memory blowing up?", "2206.10552"),
    ("Is a plain convolutional design able to beat attention-based encoders at labelling every pixel of a scene?", "2209.08575"),
    ("Multi-branch encoder-decoder with attention for pixel-wise labelling of clinical scans.", "2201.05920"),
    ("Edge-aware deep model for outlining renal masses in volumetric radiology scans.", "1909.06684"),
    ("Overview of large pretrained general-purpose models applied to pixel labelling tasks.", "2408.12957"),
    ("Lifelong pixel labelling that adds new categories without erasing old ones.", "2508.05065"),
    ("Label-free discovery of coherent regions in images without any annotations.", "2102.06191"),
    ("Low-latency whole-scene labelling that runs fast on cheap embedded chips.", "2203.07908"),
    ("A plug-in module operating in the spectral domain to raise accuracy of an image model.", "2010.01177"),
    ("Finding the in-focus subject automatically in blurry-background portrait shots.", "1302.3900"),
    ("Overhead-imagery pixel labelling from an orbital camera, focusing on tiny targets.", "2310.06848"),
    ("Drone and remote-sensing image labelling that fuses coarse meaning with fine location cues.", "1911.08877"),
    ("Sharpening low-resolution hospital scans with a transformer plus a perception-driven loss.", "2302.11184"),
    ("One labelling model that generalises across different clinical imaging machines.", "2310.05572"),
    ("Wholesale pixel-and-object labelling across the frames of a moving clip.", "2306.06753"),
    ("Telling apart cultivated plants and unwanted growth in farm photos with a promptable model.", "2309.13578"),
    ("Fast object-plus-background scene labelling for a self-driving delivery robot.", "2004.02307"),
    ("Unified thing-and-stuff labelling of spinning-laser 3D scans for driverless cars.", "2102.08009"),
    ("Parsing both moving objects and static surroundings from a self-driving car's 3D range scanner.", "2011.11964"),
    ("Mixing a neural semantic model with old-school geometric grouping to label 3D laser scans.", "2108.09522"),
]

# Type C: no correct paper exists in the corpus. Recall is undefined for these;
# they are reported separately (see report()).
NO_ANSWER: list[str] = [
    "How does a GAN generate photorealistic human faces?",
    "What is a neural radiance field (NeRF) and how does it render novel views?",
    "How is optical flow estimated between consecutive video frames?",
    "How does a diffusion model denoise images step by step?",
    "What method estimates 3D human body pose from a single photo?",
    "How does a multi-object tracker keep identities across frames?",
    "How do you fine-tune a large language model with reinforcement learning from human feedback?",
    "What is contrastive language-image pretraining used for in text-to-image search?",
    "How is speech transcribed to text with a sequence-to-sequence model?",
    "How does stereo matching recover depth from two calibrated cameras?",
]


# The ANSWERABLE list is ordered: the first N_TYPE_A are paraphrase queries,
# the rest are terminology-shift queries. Keeping the split here lets report()
# break recall down by difficulty — the aggregate number alone hides that
# paraphrase retrieval is near-perfect while terminology-shift is the weak spot.
N_TYPE_A = 21
TYPE_A = ANSWERABLE[:N_TYPE_A]          # paraphrase
TYPE_B = ANSWERABLE[N_TYPE_A:]          # terminology-shift


def recall_at_k(engine: RAGEngine, k: int, subset: list[tuple[str, str]] | None = None) -> float:
    """Fraction of queries whose gold paper is in the top-k results.

    subset defaults to the full answerable set; pass TYPE_A / TYPE_B to break
    the score down by query difficulty.
    """
    queries = ANSWERABLE if subset is None else subset
    hits = sum(
        any(gold in r.source for r in engine.retrieve(q, k=k))
        for q, gold in queries
    )
    return hits / len(queries)


def no_answer_top_scores(engine: RAGEngine, k: int = 1) -> list[float]:
    """Top-1 similarity for each no-answer query.

    WHY: ideally these score LOWER than answerable queries, so a threshold
    could reject out-of-corpus questions. Reported as a robustness signal.
    """
    scores = []
    for q in NO_ANSWER:
        hits = engine.retrieve(q, k=k)
        scores.append(hits[0].score if hits else 0.0)
    return scores


def answerable_top_scores(engine: RAGEngine) -> list[float]:
    return [engine.retrieve(q, k=1)[0].score for q, _ in ANSWERABLE]


def report() -> None:
    engine = RAGEngine()
    n = len(ANSWERABLE)

    print("corpus + eval set")
    print(f"  answerable queries : {n}")
    print(f"  no-answer queries  : {len(NO_ANSWER)}")
    print(f"  total queries      : {n + len(NO_ANSWER)}")
    print()

    print("recall@k (answerable only, single-gold, synthetic ground truth)")
    for k in (1, 3, 5, 10):
        score = recall_at_k(engine, k=k)
        print(f"  recall@{k:<2}: {score:.3f}  ({round(score * n)}/{n})")
    print()

    # WHY the split: the aggregate hides that paraphrase queries retrieve almost
    # perfectly, while terminology-shift (synonyms absent from the abstract) is
    # where embedding retrieval degrades in a large corpus — the actionable finding.
    print(f"recall@k by query type   (A=paraphrase n={len(TYPE_A)}, "
          f"B=terminology-shift n={len(TYPE_B)})")
    print("        recall@1  @3     @5     @10")
    for name, subset in (("A", TYPE_A), ("B", TYPE_B)):
        scores = [recall_at_k(engine, k=k, subset=subset) for k in (1, 3, 5, 10)]
        print(f"  type {name}: " + "  ".join(f"{s:.3f}" for s in scores))
    print()

    ans = answerable_top_scores(engine)
    noa = no_answer_top_scores(engine)

    def avg(xs: list[float]) -> float:
        return sum(xs) / len(xs)

    print("top-1 similarity score (higher = more confident match)")
    print(f"  answerable mean : {avg(ans):.3f}")
    print(f"  no-answer mean  : {avg(noa):.3f}")
    print(f"  -> gap of {avg(ans) - avg(noa):.3f} indicates whether a score "
          "threshold could reject out-of-corpus queries")


if __name__ == "__main__":
    report()
