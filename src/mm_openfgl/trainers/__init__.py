from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.trainers.graphclip import GraphClipTrainer
from mm_openfgl.trainers.gft import GFTTrainer
from mm_openfgl.trainers.unigraph2 import UniGraph2Trainer
from mm_openfgl.trainers.ofa import OFATrainer
from mm_openfgl.trainers.globaltrainer import GlobalTrainer
from mm_openfgl.trainers.swapgt import SwapGTTrainer
from mm_openfgl.trainers.ragraph import RAGraphTrainer
from mm_openfgl.trainers.gqt import GQTTrainer
from mm_openfgl.trainers.gfse import GFSETrainer
from mm_openfgl.trainers.anygraph import AnyGraphTrainer

def load_trainer(args):
    if args.train_mode == "graphclip":
        return GraphClipTrainer(args)
    elif args.train_mode == "gft":
        return GFTTrainer(args)
    elif args.train_mode == "unigraph2":
        # UniGraph2 MoE pretrain expects fixed node features; skip for generation tasks.
        if getattr(args, "task", None) in ("g2text", "g2image"):
            return FGLTrainer(args)
        return UniGraph2Trainer(args)
    elif args.train_mode == "ofa":
        return OFATrainer(args)
    elif args.train_mode == "swapgt":
        return SwapGTTrainer(args)
    elif args.train_mode == "ragraph":
        return RAGraphTrainer(args)
    elif args.train_mode == "gqt":
        return GQTTrainer(args)
    elif args.train_mode == "gfse":
        return GFSETrainer(args)
    elif args.train_mode == "anygraph":
        return AnyGraphTrainer(args)
    elif args.train_mode == "global":
        return GlobalTrainer(args)
    else:
        return FGLTrainer(args)
