from __future__ import annotations

import os

os.environ[
    "PYTORCH_CUDA_ALLOC_CONF"
] = "expandable_segments:True"

import argparse
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional, cast

import torch
from esm.data import FastaBatchedDataset
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    EsmForProteinFolding,
    PreTrainedTokenizer,
)
from transformers.models.esm.openfold_utils.feats import (
    atom14_to_atom37,
)
from transformers.models.esm.openfold_utils.protein import (
    Protein,
    to_pdb,
)

MODEL_NAME = "facebook/esmfold_v1"

TensorDict = dict[str, torch.Tensor]
BatchType = tuple[list[str], TensorDict]
PDB = str


@dataclass
class EsmFold:
    model: EsmForProteinFolding
    tokenizer: PreTrainedTokenizer


@dataclass
class Args:
    input: Path
    output: Path
    chunk_size: int
    model_dir: Optional[Path]
    max_length: int
    max_residues: int

    @classmethod
    def from_namespace(
        cls,
        namespace: argparse.Namespace,
    ):
        kwargs = {
            field.name: getattr(
                namespace,
                field.name,
            )
            for field in fields(cls)
        }
        return cls(**kwargs)


def cuda_setup():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True


def init_model(
    chunk_size: int = 64,
    model_dir: Optional[Path] = None,
) -> EsmFold:

    # Load tokenizer directly from local directory
    tokenizer = cast(
        PreTrainedTokenizer,
        AutoTokenizer.from_pretrained(model_dir),
    )

    # Load model directly from local directory
    model = cast(
        EsmForProteinFolding,
        EsmForProteinFolding.from_pretrained(model_dir, low_cpu_mem_usage=True, torch_dtype=torch.float16, device_map="cuda:0"),
    )

    print("Loaded model.")

    # Move to GPU + half precision for speed
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Moving model to GPU...")
        model = model.to(device)

        print("Converting trunk to half precision...")
        model.esm = model.esm.half()
    else:
        print("CUDA not available — running on CPU.")
        device = torch.device("cpu")

    print("Setting chunk size...")
    model.trunk.set_chunk_size(chunk_size)

    model.eval()

    return EsmFold(
        model=model,
        tokenizer=tokenizer,
    )




def clean_sequence(
    label: str,
    sequence: Optional[str],
    max_length: int,
) -> Optional[str]:

    valid_aas = set(
        "ACDEFGHIKLMNPQRSTVWYXBZUO"
    )

    if sequence is None:
        print(
            f"[SKIP] NONE sequence: "
            f"{label}"
        )
        return None

    sequence = sequence.strip().upper()

    if len(sequence) == 0:
        print(
            f"[SKIP] EMPTY sequence: "
            f"{label}"
        )
        return None

    sequence = (
        sequence.replace(" ", "")
        .replace("\n", "")
        .replace("\r", "")
    )

    cleaned = "".join(
        aa
        for aa in sequence
        if aa in valid_aas
    )

    if len(cleaned) == 0:
        print(
            f"[SKIP] INVALID sequence: "
            f"{label}"
        )
        return None

    if len(cleaned) > max_length:
        print(
            f"[SKIP] HUGE sequence: "
            f"{label} "
            f"({len(cleaned)} aa)"
        )
        return None

    return cleaned


def tokenize(
    batch: list[tuple[str, str]],
    config: EsmFold,
    max_length: int,
) -> BatchType:

    labels: list[str] = []
    sequences: list[str] = []

    for label, sequence in batch:

        cleaned = clean_sequence(
            label,
            sequence,
            max_length,
        )

        if cleaned is None:
            continue

        labels.append(label)
        sequences.append(cleaned)

    if len(sequences) == 0:
        raise ValueError(
            "All sequences in batch "
            "were invalid"
        )

    tokens = cast(
        TensorDict,
        config.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        ),
    )

    tokens = {
        k: v.to(config.model.device)
        for k, v in tokens.items()
    }

    return labels, tokens


def build_batches(
    dataset,
    max_residues: int,
):
    batch = []
    residue_count = 0

    for label, sequence in dataset:

        seq_len = len(sequence)

        if (
            batch
            and residue_count + seq_len
            > max_residues
        ):
            yield batch

            batch = []
            residue_count = 0

        batch.append(
            (label, sequence)
        )

        residue_count += seq_len

    if batch:
        yield batch


@torch.inference_mode()
def predict(
    model: EsmForProteinFolding,
    tokens: TensorDict,
) -> TensorDict:

    outputs = model(**tokens)
    return outputs


def predict_pdb(
    model: EsmForProteinFolding,
    batch: BatchType,
) -> list[PDB]:

    labels, tokens = batch

    seqlens = (
        tokens["attention_mask"]
        .sum(dim=1)
        .cpu()
        .numpy()
    )

    output = predict(
        model,
        tokens,
    )

    final_atom_pos = (
        atom14_to_atom37(
            output["positions"][-1],
            output,
        )
        .cpu()
        .numpy()
    )

    final_atom_mask = (
        output["atom37_atom_exists"]
        .cpu()
        .numpy()
    )

    plddt_scores = (
        output["plddt"]
        .cpu()
        .numpy()
    )

    residue_index = (
        output["residue_index"]
        .cpu()
        .numpy()
        + 1
    )

    aatype = (
        output["aatype"]
        .cpu()
        .numpy()
    )

    pdbs: list[PDB] = []

    for (
        name,
        atom_pos,
        mask,
        plddt_score,
        resid,
        aa,
        seqlen,
    ) in zip(
        labels,
        final_atom_pos,
        final_atom_mask,
        plddt_scores,
        residue_index,
        aatype,
        seqlens,
    ):

        atom_pos = atom_pos[:seqlen]
        mask = mask[:seqlen]
        plddt_score = plddt_score[:seqlen]
        resid = resid[:seqlen]
        aa = aa[:seqlen]

        protein = Protein(
            aatype=aa,
            atom_positions=atom_pos,
            atom_mask=mask,
            residue_index=resid,
            b_factors=plddt_score,
            remark=name,
        )

        pdbs.append(
            to_pdb(protein)
        )

    return pdbs


def parse_args() -> Args:

    parser = argparse.ArgumentParser(
        description="ESMFold"
    )

    parser.add_argument(
        "-i",
        "--input",
        metavar="FILE",
        type=Path,
        required=True,
        help="Input FASTA file",
    )

    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        type=Path,
        default="output.pdb",
        help="Output concatenated PDB file",
    )

    parser.add_argument(
        "--chunk-size",
        metavar="INT",
        type=int,
        default=64,
        choices=[
            8,
            16,
            32,
            64,
            128,
        ],
        help=(
            "Axial attention "
            "chunk size"
        ),
    )

    parser.add_argument(
        "--max-length",
        metavar="INT",
        type=int,
        default=2000,
        help=(
            "Maximum protein "
            "length allowed"
        ),
    )

    parser.add_argument(
        "--max-residues",
        metavar="INT",
        type=int,
        default=3500,
        help=(
            "Maximum total residues "
            "per batch"
        ),
    )

    parser.add_argument(
        "--model-dir",
        metavar="DIR",
        type=Path,
        default=Path(
            "esmfold_model/"
            "huggingface/hub"
        ),
        help=(
            "Local HuggingFace "
            "model directory"
        ),
    )

    return Args.from_namespace(
        parser.parse_args()
    )


def main():

    args = parse_args()

    cuda_setup()

    config = init_model(
        chunk_size=args.chunk_size,
        model_dir=args.model_dir,
    )

    dataset = list(
        FastaBatchedDataset.from_file(
            args.input
        )
    )

    dataset.sort(
        key=lambda x: len(x[1]),
        reverse=True,
    )

    batches = build_batches(
        dataset,
        args.max_residues,
    )

    idx_file = args.output.with_name(
        f"{args.output.name}.idx"
    )

    start_byte_idx = 0

    with (
        args.output.open("w") as fpdata,
        idx_file.open("w") as fpidx,
    ):

        for (
            batch_num,
            raw_batch,
        ) in enumerate(
            tqdm(
                batches,
                desc="Batch",
            )
        ):

            try:

                batch = tokenize(
                    raw_batch,
                    config=config,
                    max_length=args.max_length,
                )

                labels, tokens = batch

                seqlens = (
                    tokens[
                        "attention_mask"
                    ]
                    .sum(dim=1)
                    .cpu()
                    .tolist()
                )

                print(
                    f"[INFO] "
                    f"Batch {batch_num} "
                    f"n={len(seqlens)} "
                    f"max={max(seqlens)} "
                    f"sum={sum(seqlens)}"
                )

                pdbs = predict_pdb(
                    config.model,
                    batch,
                )

            except RuntimeError as e:

                if (
                    "out of memory"
                    in str(e).lower()
                ):

                    print(
                        f"\n[OOM] "
                        f"Batch {batch_num}"
                    )

                    try:
                        print(
                            "Lengths="
                            f"{seqlens}"
                        )
                    except Exception:
                        pass

                    try:
                        del batch
                    except Exception:
                        pass

                    torch.cuda.empty_cache()

                    continue

                raise

            except Exception as e:

                print(
                    f"\n[ERROR] "
                    f"Unexpected failure "
                    f"in batch "
                    f"{batch_num}"
                )

                print(str(e))

                torch.cuda.empty_cache()

                continue

            for pdb in pdbs:

                n_bytes = fpdata.write(
                    pdb
                )

                end_byte_idx = (
                    start_byte_idx
                    + n_bytes
                )

                fpidx.write(
                    f"{start_byte_idx}"
                    f"\t"
                    f"{end_byte_idx}\n"
                )

                start_byte_idx += (
                    n_bytes
                )

            del pdbs
            del batch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
