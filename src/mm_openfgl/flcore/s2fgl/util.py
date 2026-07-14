
import torch
import numpy as np
import torch.nn.functional as F

import scipy.sparse as sp

from torch_geometric.utils import to_dense_adj
from scipy.sparse.linalg import eigsh

def get_unnormalized_low_freq_matrix(edge_index,num_nodes):

    values = torch.ones(edge_index.shape[1], dtype=torch.float).to(edge_index.device)
    adj_low_unnormalized = torch.sparse_coo_tensor(edge_index,values,size=(num_nodes, num_nodes))
    
    return adj_low_unnormalized

def normalize_tensor(mx, eqvar=None):
    """
    Row-normalize sparse matrix
    """
    rowsum = torch.sum(mx, 1)
    if eqvar:
        r_inv = torch.pow(rowsum, -1 / eqvar).flatten()
        r_inv[torch.isinf(r_inv)] = 0.0
        r_mat_inv = torch.diag(r_inv)
        mx = torch.mm(r_mat_inv, mx)
        return mx

    else:
        r_inv = torch.pow(rowsum, -1).flatten()
        r_inv[torch.isinf(r_inv)] = 0.0
        r_mat_inv = torch.diag(r_inv)
        mx = torch.mm(r_mat_inv, mx)
        return mx

def personalized_pagerank(edge_index, num_nodes, alpha=0.85, eps=1e-6, device='cuda'):
    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes).squeeze(0).to(device)
    degree = torch.sum(adj, dim=1)
    deg_inv = torch.diag(1.0 / (degree + eps))
    A_hat = deg_inv @ adj
    I = torch.eye(num_nodes, device=device)
    P = torch.inverse(I - (1 - alpha) * A_hat)
    return P


def federated_knowledge_distillation_loss(local_features, global_features, codebook_embeddings, temperature=1, lamb=10):

    if isinstance(codebook_embeddings, np.ndarray):
        codebook_embeddings = codebook_embeddings.reshape(-1, codebook_embeddings.shape[-1])
        codebook_embeddings = torch.tensor(codebook_embeddings, dtype=local_features.dtype, device=local_features.device)
    elif isinstance(codebook_embeddings, dict):
        # print(codebook_embeddings.values())
        codebook_embeddings = torch.stack(list(codebook_embeddings.values()), dim=0)
    tea_sim = F.cosine_similarity(global_features.unsqueeze(1), codebook_embeddings.unsqueeze(0), dim=-1)
    tea_soft_token_assignments = tea_sim / temperature
    tea_soft_token_assignments = F.softmax(tea_soft_token_assignments, dim=-1)
    stu_sim = F.cosine_similarity(local_features.unsqueeze(1), codebook_embeddings.unsqueeze(0), dim=-1)
    stu_soft_token_assignments = stu_sim / temperature
    stu_soft_token_assignments = F.log_softmax(stu_soft_token_assignments, dim=-1)
    kl_loss = F.kl_div(stu_soft_token_assignments, tea_soft_token_assignments, reduction='batchmean')
    kl_loss = kl_loss * (temperature ** 2) * lamb
    return kl_loss


def calculate_fgma_loss(local_features, global_features, top_k=10):
    def compute_sparse_similarity_matrix(features, k=3):
        device = features.device
        similarity_matrix = F.cosine_similarity(features.unsqueeze(1), features.unsqueeze(0), dim=-1)
        values, indices = similarity_matrix.topk(k + 1, dim=1)
        num_nodes = features.size(0)
        row_indices = torch.arange(num_nodes, device=device).repeat_interleave(k + 1)
        col_indices = indices.view(-1)
        values = values.view(-1)
        sparse_matrix = torch.sparse_coo_tensor(
            torch.stack([row_indices, col_indices]),
            values,
            size=(num_nodes, num_nodes)
        )
        return sparse_matrix
    def compute_sparse_laplacian(sparse_similarity_matrix):
        device = sparse_similarity_matrix.device
        degree_values = torch.sparse.sum(sparse_similarity_matrix, dim=1).to_dense()
        degree_matrix = torch.sparse_coo_tensor(
            torch.stack([torch.arange(degree_values.size(0), device=device),
                        torch.arange(degree_values.size(0), device=device)]),
            degree_values.to(device),
            size=sparse_similarity_matrix.shape,
            device=device
        )
        laplacian_matrix = degree_matrix - sparse_similarity_matrix
        return laplacian_matrix

    def top_bottom_eigenvectors_sparse(laplacian_matrix, k=10):
        laplacian_sparse = sp.coo_matrix(laplacian_matrix.to_dense().detach().cpu().numpy())
        eigenvalues_small, eigenvectors_small = eigsh(laplacian_sparse, k=k, which='SM',
                                                    maxiter=6000,
                                                    tol=1e-3
                                                    )
        eigenvalues_large, eigenvectors_large = eigsh(laplacian_sparse, k=k, which='LM',
                                                    maxiter=6000,
                                                    tol=1e-3
                                                    )

        top_k_smallest = torch.tensor(eigenvectors_small, dtype=torch.float32, device=laplacian_matrix.device)
        top_k_largest = torch.tensor(eigenvectors_large, dtype=torch.float32, device=laplacian_matrix.device)
        return top_k_smallest, top_k_largest

    def project_features_onto_eigenvectors(eigenvectors, features):
        projected_features = [torch.mm(torch.mm(eigenvectors[:, i].view(-1, 1), eigenvectors[:, i].view(1, -1)), features)
                            for i in range(eigenvectors.shape[1])]
        return projected_features

    def calculate_projection_loss(projected_local, projected_global):
        return sum(F.mse_loss(loc, glob) for loc, glob in zip(projected_local, projected_global))
    local_similarity_matrix = compute_sparse_similarity_matrix(local_features)
    global_similarity_matrix = compute_sparse_similarity_matrix(global_features)
    local_laplacian = compute_sparse_laplacian(local_similarity_matrix)
    global_laplacian = compute_sparse_laplacian(global_similarity_matrix)
    local_smallest_eigenvectors, local_largest_eigenvectors = top_bottom_eigenvectors_sparse(local_laplacian, k=top_k)
    global_smallest_eigenvectors, global_largest_eigenvectors =  top_bottom_eigenvectors_sparse(global_laplacian, k=top_k)
    local_proj_small = project_features_onto_eigenvectors(local_smallest_eigenvectors, local_features)
    global_proj_small = project_features_onto_eigenvectors(global_smallest_eigenvectors, global_features)
    local_proj_large = project_features_onto_eigenvectors(local_largest_eigenvectors, local_features)
    global_proj_large = project_features_onto_eigenvectors(global_largest_eigenvectors, global_features)
    loss_small = calculate_projection_loss(local_proj_small, global_proj_small)
    loss_large = calculate_projection_loss(local_proj_large, global_proj_large)
    total_loss = loss_small + loss_large
    return total_loss

def calculate_projection_loss(smallest_eigenvectors, largest_eigenvectors, output1, output2):
    def transform_output(eigenvectors_np, output_np):
        eigenvectors = torch.from_numpy(eigenvectors_np).float().to('cuda')
        output = output_np.float().to('cuda')
        transformed_outputs = []
        for i in range(eigenvectors.shape[1]):
            eigenvector = eigenvectors[:, i].view(-1, 1)
            projection_matrix = torch.mm(eigenvector, eigenvector.t())
            transformed_output = torch.mm(projection_matrix, output)
            transformed_outputs.append(transformed_output)
        return transformed_outputs
    proj_output1_small = transform_output(smallest_eigenvectors, output1)
    proj_output2_small = transform_output(smallest_eigenvectors, output2)
    proj_output1_large = transform_output(largest_eigenvectors, output1)
    proj_output2_large = transform_output(largest_eigenvectors, output2)
    loss_small = 0
    for o1, o2 in zip(proj_output1_small, proj_output2_small):
        loss_small += F.mse_loss(o1, o2)
    loss_large = 0
    for o1, o2 in zip(proj_output1_large, proj_output2_large):
        loss_large += F.mse_loss(o1, o2)
    return loss_large, loss_small

def select_important_nodes_lis_K(data,train_mask,device, alpha=0.85):

    edge_index = data.edge_index.to(device)
    num_nodes = data.num_nodes
    train_mask = train_mask.to(device)
    t = train_mask.float().to(device)
    P = personalized_pagerank(edge_index, num_nodes, alpha, device=device)
    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes).squeeze(0).to(device)
    degree = torch.sum(adj, dim=1)
    deg_inv = torch.diag(1.0 / (degree + 1e-6)).to(device)
    A_hat = deg_inv @ adj
    I = torch.eye(num_nodes, device=device)
    P_prime = alpha * torch.inverse(I - (1 - alpha) * A_hat)
    Lambda_s = torch.max(P * t, dim=1).values
    labeled_nodes = torch.where(train_mask)[0].to(device)
    Lambda_l = torch.sum(P_prime[:, labeled_nodes], dim=1)
    Lambda_SALC = Lambda_s + Lambda_l
    top_k = int(num_nodes/5)
    _, top_indices = torch.topk(Lambda_SALC, top_k)
    return top_indices