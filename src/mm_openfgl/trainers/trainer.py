import os
import torch
import random
from mm_openfgl.data.distributed_dataset_loader import FGLDataset
from mm_openfgl.utils.basic_utils import load_client, load_server,compute_graph_diagnostics
from mm_openfgl.utils.logger import Logger
import time
import pickle
import time


class FGLTrainer:
    """
    Federated Graph Learning Trainer class to manage the training and evaluation process.

    Attributes:
        args (Namespace): Arguments containing model and training configurations.
        message_pool (dict): Dictionary to manage messages between clients and server.
        device (torch.device): Device to run the computations on.
        clients (list): List of client instances.
        server (object): Server instance.
        evaluation_result (dict): Dictionary to store the best evaluation results.
        logger (Logger): Logger instance to log training and evaluation metrics.
    """
    
    
    def __init__(self, args):
        """
        Initialize the FGLTrainer with provided arguments and dataset.

        Args:
            args (Namespace): Arguments containing model and training configurations.
        """
        self.args = args
        self.message_pool = {}
        self.best_model_path = os.path.join(args.output_dir, "best_global_model.pth") if hasattr(args, "output_dir") else None
        fgl_dataset = FGLDataset(args)
        self.device = torch.device(f"cuda:{args.gpuid}" if (torch.cuda.is_available() and args.use_cuda) else "cpu")
        self.clients = [load_client(args, client_id, fgl_dataset.local_data[client_id], fgl_dataset.processed_dir, self.message_pool, self.device) for client_id in range(self.args.num_clients)]
        self.server = load_server(args, fgl_dataset.global_data, fgl_dataset.processed_dir, self.message_pool, self.device)
        self.client_loaders = fgl_dataset.client_loaders
        if self.client_loaders is not None:
            for client_id in range(self.args.num_clients):
                self.clients[client_id].task.loader = self.client_loaders[client_id]
        # Generation tasks must track both ROUGE-L and BLEU for logging and CSV export.
        if self.args.task in ["g2text", "g2image"]:
            self.args.metrics = ["rougeL", "bleu4"]
        self.evaluation_result = {"best_round":0}
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred", "modal_match", "modal_retrieval", "modal_align"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_val_{metric}"] = 0
                self.evaluation_result[f"best_test_{metric}"] = 0
        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_{metric}"] = 0
        elif self.args.task in ["g2text", "g2image"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_{metric}"] = 0
        
        # for client_id in range(self.args.num_clients):
        #     # print(self.clients[client_id].task.data.edge_index)
        #     # print(self.clients[client_id].task.data.x)
        #     # print(self.clients[client_id].task.data.y)
        #     result = compute_graph_diagnostics(self.clients[client_id].task.data.edge_index, self.clients[client_id].task.data.y)
        #     print(f"Client {client_id} graph diagnostics: {result}")
        self.logger = Logger(args, self.message_pool, fgl_dataset.processed_dir, self.server.personalized)
    
    def preprocess(self):
        if self.args.fl_algorithm == "fgc":
            for round_id in range(self.args.num_rounds):
                sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
                print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
                self.message_pool["round"] = round_id
                self.message_pool["sampled_clients"] = sampled_clients
                self.server.send_message_pre()
                for client_id in sampled_clients:
                    self.clients[client_id].execute_pre()
                    self.clients[client_id].send_message_pre()
                self.server.execute_pre()
                
                # self.evaluate()
                # print("-"*50)
        elif self.args.fl_algorithm == "fml":
            for client_id in range(self.args.num_clients):
                self.clients[client_id].initialize(self.server.task.model)
        elif self.args.fl_algorithm == "reefl":
            for client_id in range(self.args.num_clients):
                self.clients[client_id].initialize(self.server.task.model)
        elif self.args.fl_algorithm == "fedmvp":
            if not self.args.modal_iid:
                for client_id in range(self.args.num_clients):
                    self.clients[client_id].initialize(self.server.task.model, self.server.v2t_decoder, self.server.t2v_decoder)
        elif self.args.fl_algorithm == "pepsy":
            for client_id in range(self.args.num_clients):
                self.clients[client_id].initialize(self.server.task.model)
            self.server.initialize()
        # elif self.args.fl_algorithm == "fedmac":
        #     for client_id in range(self.args.num_clients):
        #         self.clients[client_id].initialize(self.server.task.model)
        elif self.args.fl_algorithm == "fedlap":
            sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
            self.message_pool["sampled_clients"] = sampled_clients
            self.server.initialize()
            for client_id in range(self.args.num_clients):
                self.clients[client_id].initialize(self.server.global_degrees[client_id])
            for k in range(self.server.r):
                qs_collected, cross_effects = [], []
                for i, c in enumerate(self.clients):
                    q_collected, cross_effect = c.arnoldi()
                    qs_collected.append(q_collected)
                    cross_effects.append(cross_effect)
                cross_effects = self.server.arnoldi(qs_collected, cross_effects)
                
                for i, c in enumerate(self.clients):
                    c.next_q = c.arnoldi_apply_cross_part(cross_effects[i])
                for i in range(k+1):
                    dot = sum([torch.sum(c.V_k[i] * c.next_q) for c in self.clients])
                    self.server.H[i, k] = dot
                    for c in self.clients: 
                        c.next_q -= dot * c.V_k[i]

                norm = torch.sqrt(sum([torch.sum(c.next_q**2) for c in self.clients]))
                self.server.H[k+1, k] = norm
                if norm < 1e-9: break
                for c in self.clients:
                    c.V_k.append(c.next_q / norm)
            
            H_small = self.server.H[:-1, :]
            evals, evecs = torch.linalg.eigh(H_small)
            for c in self.clients:
                Q = torch.stack(c.V_k[:-1], dim=1)
                U_local = torch.matmul(Q, evecs)
                c.set_spectral_data(U_local, evals)

        pass
  
    def train(self):
        """
        Train the model over a specified number of rounds, performing federated learning with the clients.
        """
        self.preprocess()
        for round_id in range(self.args.num_rounds):
            sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
            print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients
            self.server.send_message()
            for client_id in sampled_clients:
                self.clients[client_id].execute()
                self.clients[client_id].send_message()
            self.server.execute()
            if self.args.fl_algorithm == "fcgl":
                for client_id in sampled_clients:
                    self.clients[client_id].update_buffer()
            self.evaluate()
            print("-"*50)
            
        self.logger.save()
        
        # Save the global model after training
        # if hasattr(self.server, 'save_global_model'):
        #     save_path = f"{self.args.output_dir}/global_model.pth"
        #     self.server.save_global_model(save_path)
        
        
        
    def _evaluate_generation(self):
        """Evaluate generation tasks (g2text / g2image) per client and aggregate."""
        evaluation_result = {"current_round": self.message_pool["round"]}
        for metric in self.args.metrics:
            evaluation_result[f"current_{metric}"] = 0

        tot_samples = 0
        for client_id in range(self.args.num_clients):
            num_samples = self.clients[client_id].task.num_samples
            result = self.clients[client_id].task.evaluate()
            if result is None:
                continue
            for metric in self.args.metrics:
                if metric in result:
                    evaluation_result[f"current_{metric}"] += result[metric] * num_samples
            tot_samples += num_samples

        if tot_samples > 0:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] /= tot_samples

        improved = False
        if tot_samples > 0 and evaluation_result.get(f"current_{self.args.metrics[0]}", 0) > self.evaluation_result.get(f"best_{self.args.metrics[0]}", 0):
            improved = True
            for metric in self.args.metrics:
                self.evaluation_result[f"best_{metric}"] = evaluation_result[f"current_{metric}"]
            self.evaluation_result["best_round"] = evaluation_result["current_round"]

        current_output = f"curr_round: {evaluation_result['current_round']}\t" + \
            "\t".join([f"curr_{m}: {evaluation_result.get(f'current_{m}', 0):.4f}" for m in self.args.metrics])
        best_output = f"best_round: {self.evaluation_result['best_round']}\t" + \
            "\t".join([f"best_{m}: {self.evaluation_result.get(f'best_{m}', 0):.4f}" for m in self.args.metrics])
        print(current_output)
        print(best_output)

        self.logger.add_log(evaluation_result)
        return evaluation_result

    def evaluate(self):
        """
        Evaluate the model based on the specified evaluation mode and task.

        Raises:
            ValueError: If the evaluation mode is not supported by the personalized algorithm.
        """
        # download -> local-train -> evaluate on local data
        evaluation_result = {"current_round": self.message_pool["round"]}
        
        if self.args.task in ["g2text", "g2image"]:
            return self._evaluate_generation()

        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred", "modal_match", "modal_retrieval", "modal_align"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_val_{metric}"] = 0
                evaluation_result[f"current_test_{metric}"] = 0
        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] = 0

        tot_samples = 0
        one_time_infer = False
        
        
        for client_id in range(self.args.num_clients):
            if self.args.evaluation_mode == "local_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.clients[client_id].task.evaluate()
            elif self.args.evaluation_mode == "local_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.clients[client_id].task.evaluate(self.server.task.splitted_data)
            elif self.args.evaluation_mode == "global_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                if self.server.personalized:
                    raise ValueError(f"personalized algorithm {self.args.fl_algorithm} doesn't support global model evaluation.")
                result = self.server.task.evaluate(self.clients[client_id].task.splitted_data)
            elif self.args.evaluation_mode == "global_model_on_global_data":
                num_samples = self.server.task.num_samples
                if self.server.personalized:
                    raise ValueError(f"personalized algorithm {self.args.fl_algorithm} doesn't support global model evaluation.")
                one_time_infer = True
                result = self.server.task.evaluate()
            
            if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred", "modal_match", "modal_retrieval", "modal_align"]:
                for metric in self.args.metrics:
                    val_metric, test_metric = result[f"{metric}_val"], result[f"{metric}_test"]
                    evaluation_result[f"current_val_{metric}"] += val_metric * num_samples
                    evaluation_result[f"current_test_{metric}"] += test_metric * num_samples
            elif self.args.task in ["node_clust"]:
                for metric in self.args.metrics:
                    metric_value = result[f"{metric}"]
                    evaluation_result[f"current_{metric}"] += metric_value * num_samples
            if one_time_infer:
                tot_samples = num_samples
                break
            else:
                tot_samples += num_samples
        
        
        
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred", "modal_match", "modal_retrieval", "modal_align"]:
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
        evaluation_result[f"best_test_{self.args.metrics[0]}"] = self.evaluation_result[f"best_test_{self.args.metrics[0]}"]

        return evaluation_result

        





