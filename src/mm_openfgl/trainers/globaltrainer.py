import os
import torch
import random
from mm_openfgl.data.distributed_dataset_loader import FGLDataset
from mm_openfgl.utils.basic_utils import load_client, load_server,compute_graph_diagnostics
from mm_openfgl.utils.logger import Logger


class GlobalTrainer:
    def __init__(self, args):
        self.args = args
        self.message_pool = {}
        self.best_model_path = os.path.join(args.output_dir, "best_global_model.pth") if hasattr(args, "output_dir") else None
        fgl_dataset = FGLDataset(args)
        self.device = torch.device(f"cuda:{args.gpuid}" if (torch.cuda.is_available() and args.use_cuda) else "cpu")
        
        self.server = load_server(args, fgl_dataset.global_data, fgl_dataset.processed_dir, self.message_pool, self.device)

        self.evaluation_result = {"best_round":0}
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred", "modal_match"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_val_{metric}"] = 0
                self.evaluation_result[f"best_test_{metric}"] = 0
        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_{metric}"] = 0

        self.logger = Logger(args, self.message_pool, fgl_dataset.processed_dir, self.server.personalized)
        self.args.evaluation_mode = "global_model_on_global_data"
    def preprocess(self):
        pass

    def train(self):
        self.message_pool["round"] = 1
        self.server.task.train()
        self.evaluate()


    def evaluate(self):
        """
        Evaluate the model based on the specified evaluation mode and task.

        Raises:
            ValueError: If the evaluation mode is not supported by the personalized algorithm.
        """
        # download -> local-train -> evaluate on local data
        evaluation_result = {"current_round": self.message_pool["round"]}
        
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred", "modal_match"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_val_{metric}"] = 0
                evaluation_result[f"current_test_{metric}"] = 0
        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] = 0

        tot_samples = 0
        one_time_infer = False
        
        
        
        num_samples = self.server.task.num_samples
        if self.server.personalized:
            raise ValueError(f"personalized algorithm {self.args.fl_algorithm} doesn't support global model evaluation.")
        # only one-time infer
        result = self.server.task.evaluate()
            
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred","modal_match"]:
            for metric in self.args.metrics:
                val_metric, test_metric = result[f"{metric}_val"], result[f"{metric}_test"]
                evaluation_result[f"current_val_{metric}"] += val_metric * num_samples
                evaluation_result[f"current_test_{metric}"] += test_metric * num_samples
        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                metric_value = result[f"{metric}"]
                evaluation_result[f"current_{metric}"] += metric_value * num_samples
            
        tot_samples = num_samples

        
        
        
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred", "modal_match"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_val_{metric}"] /= tot_samples
                evaluation_result[f"current_test_{metric}"] /= tot_samples
                
            if evaluation_result[f"current_val_{self.args.metrics[0]}"] > self.evaluation_result[f"best_val_{self.args.metrics[0]}"]:
                for metric in self.args.metrics:
                    self.evaluation_result[f"best_val_{metric}"] = evaluation_result[f"current_val_{metric}"]
                    self.evaluation_result[f"best_test_{metric}"] = evaluation_result[f"current_test_{metric}"]
                self.evaluation_result[f"best_round"] = evaluation_result[f"current_round"]
                if self.best_model_path and hasattr(self.server, "task") and hasattr(self.server.task, "model"):
                    torch.save(self.server.task.model.state_dict(), self.best_model_path)
                    print(f"[Checkpoint] Saved best global model to {self.best_model_path}")
            
            current_output = f"curr_round: {evaluation_result['current_round']}\t" + \
                "\t".join([f"curr_val_{metric}: {evaluation_result[f'current_val_{metric}']:.4f}\tcurr_test_{metric}: {evaluation_result[f'current_test_{metric}']:.4f}" for metric in self.args.metrics])
        
            best_output = f"best_round: {self.evaluation_result['best_round']}\t" + \
                "\t".join([f"best_val_{metric}: {self.evaluation_result[f'best_val_{metric}']:.4f}\tbest_test_{metric}: {self.evaluation_result[f'best_test_{metric}']:.4f}" for metric in self.args.metrics])
    
            print(current_output)
            print(best_output)
        else:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] /= tot_samples
        
            if evaluation_result[f"current_{self.args.metrics[0]}"] > self.evaluation_result[f"best_{self.args.metrics[0]}"]:
                for metric in self.args.metrics:
                    self.evaluation_result[f"best_{metric}"] = evaluation_result[f"current_{metric}"]
                self.evaluation_result[f"best_round"] = evaluation_result[f"current_round"]
                if self.best_model_path and hasattr(self.server, "task") and hasattr(self.server.task, "model"):
                    torch.save(self.server.task.model.state_dict(), self.best_model_path)
                    print(f"[Checkpoint] Saved best global model to {self.best_model_path}")
            
            current_output = f"curr_round: {evaluation_result['current_round']}\t" + \
                "\t".join([f"curr_{metric}: {evaluation_result[f'current_{metric}']:.4f}" for metric in self.args.metrics])
        
            best_output = f"best_round: {self.evaluation_result['best_round']}\t" + \
                "\t".join([f"best_{metric}: {self.evaluation_result[f'best_{metric}']:.4f}" for metric in self.args.metrics])
        
            print(current_output)
            print(best_output)
            
        self.logger.add_log(evaluation_result)

        return evaluation_result