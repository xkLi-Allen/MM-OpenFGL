import torch as t

def save_model(model, save_path):
    t.save(model.state_dict(), save_path)

def load_model(model, load_path):
    model.load_state_dict(t.load(load_path))

def get_state_dict(model):
    return model.state_dict()

def set_state_dict(model, state_dict, device):
    model.load_state_dict(state_dict)
    model.to(device)