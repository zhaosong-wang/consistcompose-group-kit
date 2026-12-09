"""
Training-free suppression variants for ConsistCompose layout_t2i (Topic 1, Group 6). Group kit version.
DO NOT CHANGE THIS FILE: all group results must come from the same code.

Per guided step the model predicts:
  A  = text + requested boxes                      (v_cond)
  T0 = no text                                     (text CFG branch)
  B  = text, boxes removed ("no boxes")            (coordinate CFG branch)
  C  = text + undesired (random) boxes             (neg_guidance / neg_cfg)
  D  = text + requested boxes + 1 extra box        (extra_suppression)
  X  = T0 + s_text * (A - T0)                      (text CFG, as in ConsistCompose, s_text = 4.0)

  baseline           Y = B + w * (X - B)                      (w = 1.6)
  neg_guidance       Y = B + w * (X - B) - lam * (C - B)      (+1 model run per guided step)
  neg_cfg            Y = C + w * (X - C)                      (C replaces B: no extra run, no lam)
  extra_suppression  Y = B + w * (X - B) - lam * (D - A)      (+1 model run per guided step)

Then the same global renorm as ConsistCompose: Y * min(1, |A| / |Y|).
Guidance runs only for t in cfg_interval (0.4, 1.0], exactly as the original code; outside it the step uses A.
With variant="baseline" this reproduces ConsistCompose's layout_t2i path (checked: max pixel difference 0).

C: every requested box is moved to a random place with the same size, away from all requested boxes
   (and from the other C boxes): IoU <= max_iou, else the best of `tries` places.
D: one random requested object gets one more <bbox> tag right after its own, same size, placed away
   from all requested boxes in the same way.
Random choices use random.Random(f"{box_seed}-{image_id}"): the same for every lambda and every person.
"""
import random
import re
from copy import deepcopy

import torch

VARIANTS = ("baseline", "neg_guidance", "neg_cfg", "extra_suppression")
TWO_EXTRA_RUN = ("neg_guidance", "extra_suppression")      # need one more model run per guided step
BBOX_RE = re.compile(r"<bbox>\[([^\]]*)\]</bbox>")


# ---------------------------------------------------------------- prompts for C and D (no GPU)
def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _fmt(b):
    return "<bbox>[" + ", ".join(f"{v:.3f}" for v in b) + "]</bbox>"


def parse_boxes(prompt):
    """[(start, end, [x1, y1, x2, y2]), ...] for every <bbox> tag, in order (coordinates in 0..1)."""
    return [(m.start(), m.end(), [float(v) for v in m.group(1).split(",")]) for m in BBOX_RE.finditer(prompt)]


def sample_away(rng, w, h, avoid, max_iou=0.1, tries=200):
    """A w x h box at a random place inside the image, with IoU <= max_iou to every box in `avoid`.
    If no place is found in `tries`, the place with the smallest overlap."""
    w, h = min(w, 1.0), min(h, 1.0)
    best = None
    for _ in range(tries):
        x1, y1 = rng.uniform(0, 1 - w), rng.uniform(0, 1 - h)
        b = [x1, y1, x1 + w, y1 + h]
        m = max((_iou(b, a) for a in avoid), default=0.0)
        if m <= max_iou:
            return b
        if best is None or m < best[0]:
            best = (m, b)
    return best[1]


def undesired_prompt(prompt, rng, max_iou=0.1):
    """C: same text, every box moved to a random place (same size), away from the requested boxes."""
    tags = parse_boxes(prompt)
    requested = [t[2] for t in tags]
    placed, out, pos = [], [], 0
    for start, end, b in tags:
        nb = sample_away(rng, b[2] - b[0], b[3] - b[1], requested + placed, max_iou)
        placed.append(nb)
        out += [prompt[pos:start], _fmt(nb)]
        pos = end
    out.append(prompt[pos:])
    return "".join(out), placed


def extra_box_prompt(prompt, rng, max_iou=0.1):
    """D: the requested prompt + 1 more <bbox> tag for one random requested object, away from all boxes."""
    tags = parse_boxes(prompt)
    if not tags:
        return prompt, None
    k = rng.randrange(len(tags))
    start, end, b = tags[k]
    nb = sample_away(rng, b[2] - b[0], b[3] - b[1], [t[2] for t in tags], max_iou)
    return prompt[:end] + ", " + _fmt(nb) + prompt[end:], {"object_index": k, "box": nb}


def alt_prompt_for(variant, prompt, image_id, box_seed=0, max_iou=0.1):
    """The prompt of the extra branch (C or D) for one image, or (None, None) for the baseline."""
    rng = random.Random(f"{box_seed}-{image_id}")
    if variant in ("neg_guidance", "neg_cfg"):
        return undesired_prompt(prompt, rng, max_iou)
    if variant == "extra_suppression":
        return extra_box_prompt(prompt, rng, max_iou)
    return None, None


def remove_bbox_tags(text):
    """Same as consist_compose/bagel_utils/inferencer.py (copied so this file has no heavy imports)."""
    cleaned = re.sub(r'<bbox>\[.*?\]</bbox>', '', text)
    return re.sub(r'  +', ' ', cleaned).strip()


def schedule(num_timesteps=50, timestep_shift=3.0, device=None):
    """The t value and the step size dt of each step (the ConsistCompose schedule)."""
    pts = torch.linspace(1, 0, num_timesteps, device=device)
    pts = timestep_shift * pts / (1 + (timestep_shift - 1) * pts)
    return pts[:-1], pts[:-1] - pts[1:]


# ---------------------------------------------------------------- guidance (one step)
def combine(v_cond, v_notext, v_nobox, v_extra, text_scale, coord_scale, variant, lam, renorm_min=0.0):
    """One guided step. v_nobox is B, or C for neg_cfg (the caller builds that branch from the C prompt)."""
    x = v_notext + text_scale * (v_cond - v_notext)
    y = v_nobox + coord_scale * (x - v_nobox)
    if variant == "neg_guidance":
        y = y - lam * (v_extra - v_nobox)
    elif variant == "extra_suppression":
        y = y - lam * (v_extra - v_cond)
    scale = (torch.norm(v_cond) / (torch.norm(y) + 1e-8)).clamp(min=renorm_min, max=1.0)
    return y * scale


# ---------------------------------------------------------------- sampling (GPU)
@torch.no_grad()
def _forward_flow(model, x_t, timestep, gi, guided, text_in, coord_in, extra_in,
                  text_scale, coord_scale, variant, lam, renorm_min):
    """Same as ConsistCompose's _forward_flow for layout_t2i, plus one optional extra branch."""
    packed_text_embedding = model.language_model.model.embed_tokens(gi["packed_text_ids"])
    packed_sequence = packed_text_embedding.new_zeros((sum(gi["packed_seqlens"]), model.hidden_size))
    packed_sequence[gi["packed_text_indexes"]] = packed_text_embedding
    assert timestep.unique().shape[0] == 1
    packed_pos_embed = model.latent_pos_embed(gi["packed_vae_position_ids"])
    packed_timestep_embeds = model.time_embedder(timestep)
    x = model.vae2llm(x_t) + packed_timestep_embeds + packed_pos_embed
    if x.dtype != packed_sequence.dtype:
        x = x.to(packed_sequence.dtype)
    packed_sequence[gi["packed_vae_token_indexes"]] = x
    extra_inputs = {}
    if model.use_moe:
        extra_inputs = {"mode": "gen", "packed_vae_token_indexes": gi["packed_vae_token_indexes"],
                        "packed_text_indexes": gi["packed_text_indexes"]}

    def run(pos_ids, q_idx, pkv, kv_lens, kv_idx):
        out = model.language_model.forward_inference(
            packed_query_sequence=packed_sequence, query_lens=gi["packed_seqlens"],
            packed_query_position_ids=pos_ids, packed_query_indexes=q_idx, past_key_values=pkv,
            key_values_lens=kv_lens, packed_key_value_indexes=kv_idx,
            update_past_key_values=False, is_causal=False, **extra_inputs)
        return model.llm2vae(out.packed_query_sequence)[gi["packed_vae_token_indexes"]]

    v_cond = run(gi["packed_position_ids"], gi["packed_indexes"], gi["past_key_values"],
                 gi["key_values_lens"], gi["packed_key_value_indexes"])
    if not guided:
        return v_cond
    v_notext = run(**text_in)
    v_nobox = run(**coord_in)
    v_extra = run(**extra_in) if extra_in is not None else None
    return combine(v_cond, v_notext, v_nobox, v_extra, text_scale, coord_scale, variant, lam, renorm_min)


@torch.no_grad()
def generate(inferencer, prompt, variant="baseline", lam=0.0, alt_prompt=None, image_shape=(1024, 1024),
             cfg_text_scale=4.0, cfg_img_scale=1.0, cfg_coord_scale=1.6, cfg_interval=(0.4, 1.0),
             timestep_shift=3.0, num_timesteps=50, cfg_renorm_min=0.0, cfg_renorm_type="global"):
    """One layout_t2i image with the chosen variant. Same order of model calls as the original code,
    so the noise from torch's random state is the same for the same seed."""
    assert variant in VARIANTS, variant
    assert cfg_img_scale == 1.0 and cfg_renorm_type == "global", "only the layout_t2i settings are supported"
    if variant != "baseline":
        assert alt_prompt, "this variant needs the C or D prompt"
    model = inferencer.model

    def cfg_in(ctx):
        g = model.prepare_vae_latent_cfg(curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], image_sizes=[image_shape])
        return dict(pos_ids=g["cfg_packed_position_ids"], q_idx=g["cfg_packed_query_indexes"],
                    pkv=ctx["past_key_values"], kv_lens=g["cfg_key_values_lens"], kv_idx=g["cfg_packed_key_value_indexes"])

    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        gen = inferencer.init_gen_context()
        text_ctx = deepcopy(gen)                                     # no text (text CFG branch)
        gen = inferencer.update_context_text(prompt, gen)            # A
        coord_text = alt_prompt if variant == "neg_cfg" else remove_bbox_tags(prompt)
        coord_ctx = inferencer.update_context_text(coord_text, inferencer.init_gen_context())   # B (or C)
        extra_ctx = (inferencer.update_context_text(alt_prompt, inferencer.init_gen_context())  # C or D
                     if variant in TWO_EXTRA_RUN else None)

        gi = model.prepare_vae_latent(curr_kvlens=gen["kv_lens"], curr_rope=gen["ropes"],
                                      image_sizes=[image_shape], new_token_ids=inferencer.new_token_ids)
        gi["past_key_values"] = gen["past_key_values"]
        text_in, coord_in = cfg_in(text_ctx), cfg_in(coord_ctx)
        extra_in = cfg_in(extra_ctx) if extra_ctx is not None else None

        x_t = gi["packed_init_noises"]
        timesteps, dts = schedule(num_timesteps, timestep_shift, x_t.device)
        for t, dt in zip(timesteps, dts):
            timestep = torch.tensor([t] * x_t.shape[0], device=x_t.device)
            guided = bool(t > cfg_interval[0] and t <= cfg_interval[1])
            v_t = _forward_flow(model, x_t, timestep, gi, guided, text_in, coord_in, extra_in,
                                cfg_text_scale, cfg_coord_scale, variant, lam, cfg_renorm_min)
            x_t = x_t - v_t.to(x_t.device) * dt
        latent = x_t.split((gi["packed_seqlens"] - 2).tolist())
        return inferencer.decode_image(latent[0], image_shape)
