"""Training-only matched-input flow-velocity preservation."""
def action_anchor(student, teacher, batch, seed, device, limit=16):
    import torch
    from scripts.train_lewam import _IMG_MEAN, _IMG_STD
    from .reproducibility import rng_scope
    if student.goal_cond or student.num_views != 1: raise ValueError('Pilot requires the existing unconditioned single-view policy')
    images, pad, target, valid = [x[:limit].to(device) for x in batch[:4]]
    b, h = images.shape[:2]
    pixels = (images.reshape(b*h,*images.shape[-3:]).float()/255-_IMG_MEAN.to(device))/_IMG_STD.to(device)
    was_training = student.training
    student.eval(); teacher.eval()
    try:
        with rng_scope(seed, device):
            tau = torch.rand(b, device=device)
            noise = torch.randn(b, student.num_actions_pred, student.action_raw_dim, device=device)
            noisy = noise*(1-tau[:,None,None])+target.float()*tau[:,None,None]
            clean = torch.zeros(b,student.n_clean_actions,student.action_raw_dim,device=device)
            state = torch.zeros(b,student.n_state_tokens,student.z_dim,device=device)
            one = torch.ones(b,device=device)
            with torch.no_grad():
                z = teacher.encode(pixels).reshape(b,h,-1)
                desired,_ = teacher.forward_mot(z,pad,clean,noisy,state,tau,one)
            z = student.encode(pixels).reshape(b,h,-1)
            predicted,_ = student.forward_mot(z,pad,clean,noisy,state,tau,one)
            return student._masked_mse(predicted,desired,valid)
    finally:
        student.train(was_training); student.encoder.eval()
