import torch


def gradient_cosine(first, second):
    first = torch.cat([value.reshape(-1) for value in first])
    second = torch.cat([value.reshape(-1) for value in second])
    denominator = torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second)
    if float(denominator) <= 1e-20:
        return 0.0
    return float(torch.dot(first, second) / denominator)


def loss_gradients(losses, parameters):
    result = {}
    for name, loss in losses.items():
        gradients = torch.autograd.grad(
            loss, parameters, retain_graph=True, allow_unused=True)
        result[name] = torch.cat([
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for gradient, parameter in zip(gradients, parameters)
        ])
    return result


def parameter_norm(gradient):
    return float(torch.linalg.vector_norm(gradient))


def decoupled_evac_backward(model, losses, optimizer, evac_weight=1.0, alive_weight=0.1,
                            density_weight=1.0, density_change_weight=0.0, loss_scale=1.0):
    head = model.exit_evac_head if hasattr(model, "exit_evac_head") else model.evac_head
    head_parameters = set(head.parameters())
    main_parameters = [parameter for parameter in model.parameters() if parameter not in head_parameters]
    main_loss = loss_scale * (losses["destination"] + 0.5 * losses["velocity"]
                              + density_weight * losses["density"] + density_change_weight * losses["density_change"])
    evac_loss = loss_scale * (evac_weight * losses["evac"] + alive_weight * losses["alive"])
    main_gradients = torch.autograd.grad(
        main_loss, main_parameters, retain_graph=True, allow_unused=True)
    evac_gradients = torch.autograd.grad(
        evac_loss, head.parameters(), retain_graph=True, allow_unused=True)
    optimizer.zero_grad()
    for parameter, gradient in zip(main_parameters, main_gradients):
        parameter.grad = gradient
    for parameter, gradient in zip(head.parameters(), evac_gradients):
        parameter.grad = gradient
    optimizer.step()
