import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FocalLoss(nn.Module):
    """
    Focal Loss implementation for addressing class imbalance.
    
    Focal Loss = -α(1-p_t)^γ * log(p_t)
    where p_t is the predicted probability for the true class.
    
    Args:
        alpha: Weighting factor for rare class (default: 1.0)
        gamma: Focusing parameter (default: 2.0)
        reduction: Specifies the reduction to apply to the output
    """
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        # Calculate binary cross entropy part (equivalent to F.binary_cross_entropy_with_logits(inputs, targets, reduction='none'))
        logpt = F.logsigmoid(inputs)
        log1_minus_pt = F.logsigmoid(-inputs)
        
        # This is -log(pt) for the target class
        ce_loss_raw = -(targets * logpt + (1 - targets) * log1_minus_pt)
        
        # p_t is the probability of the target class
        pt = torch.exp(-ce_loss_raw)
        
        # Calculate focal term (1 - p_t)^gamma
        focal_term = (1 - pt) ** self.gamma
        
        # Combine everything
        loss = focal_term * ce_loss_raw
        
        # Apply alpha weighting (if alpha is a scalar or per-class tensor)
        if isinstance(self.alpha, (float, int)):
            if self.alpha != 1.0:
                alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
                loss = alpha_t * loss
        elif isinstance(self.alpha, torch.Tensor):
            # Ensure alpha_t is broadcastable to loss shape
            alpha_t = self.alpha.expand_as(targets) * targets + (1 - self.alpha.expand_as(targets)) * (1 - targets)
            loss = alpha_t * loss
            
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class LabelSmoothingBCEWithLogitsLoss(nn.Module):
    """
    Binary Cross Entropy with Logits Loss with label smoothing.
    
    Args:
        smoothing: Label smoothing factor (default: 0.1)
        reduction: Specifies the reduction to apply to the output
        pos_weight: Tensor of shape (C,) with weights for positive examples.
    """
    def __init__(self, smoothing=0.1, reduction='mean', pos_weight=None):
        super(LabelSmoothingBCEWithLogitsLoss, self).__init__()
        self.smoothing = smoothing
        self.reduction = reduction
        self.pos_weight = pos_weight
        
    def forward(self, inputs, targets):
        # Apply label smoothing
        targets_smooth = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(inputs, targets_smooth, reduction=self.reduction, pos_weight=self.pos_weight)

class CombinedLoss(nn.Module):
    """
    Combined loss function that can use multiple loss components.
    
    Args:
        focal_weight: Weight for focal loss component
        bce_weight: Weight for BCE loss component
        focal_alpha: Alpha parameter for focal loss
        focal_gamma: Gamma parameter for focal loss
        label_smoothing: Label smoothing factor
    """
    def __init__(self, focal_weight=0.7, bce_weight=0.3, focal_alpha=1.0, 
                 focal_gamma=2.0, label_smoothing=0.1):
        super(CombinedLoss, self).__init__()
        self.focal_weight = focal_weight
        self.bce_weight = bce_weight
        
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.bce_loss = LabelSmoothingBCEWithLogitsLoss(smoothing=label_smoothing)
        
    def forward(self, inputs, targets):
        focal = self.focal_loss(inputs, targets)
        bce = self.bce_loss(inputs, targets)
        return self.focal_weight * focal + self.bce_weight * bce

def calculate_class_weights(labels, method='balanced'):
    """
    Calculate class weights for handling class imbalance.
    
    Args:
        labels: Binary labels tensor of shape (N, C)
        method: Method to calculate weights ('balanced', 'inverse', 'sqrt')
    
    Returns:
        class_weights: Tensor of shape (C,) with weights for each class
    """
    if method == 'balanced':
        # Balanced weights: n_samples / (n_classes * np.bincount(y))
        pos_counts = labels.sum(dim=0)
        neg_counts = labels.shape[0] - pos_counts
        total = labels.shape[0]
        
        pos_weights = total / (2 * pos_counts)
        neg_weights = total / (2 * neg_counts)
        
        # Return positive weights (for BCEWithLogitsLoss)
        return pos_weights
    
    elif method == 'inverse':
        # Inverse frequency weights
        pos_counts = labels.sum(dim=0)
        return labels.shape[0] / pos_counts
    
    elif method == 'sqrt':
        # Square root of inverse frequency
        pos_counts = labels.sum(dim=0)
        return torch.sqrt(labels.shape[0] / pos_counts)
    
    else:
        raise ValueError(f"Unknown method: {method}")

class AdaptiveFocalLoss(nn.Module):
    """
    Adaptive Focal Loss that automatically adjusts alpha based on class frequency.
    
    Args:
        gamma: Focusing parameter (default: 2.0)
        reduction: Specifies the reduction to apply to the output
    """
    def __init__(self, gamma=2.0, reduction='mean'):
        super(AdaptiveFocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer('class_counts', None)
        
    def update_class_counts(self, labels):
        """Update class frequency counts for adaptive alpha calculation."""
        if self.class_counts is None:
            self.class_counts = labels.sum(dim=0)
        else:
            self.class_counts += labels.sum(dim=0)
    
    def forward(self, inputs, targets):
        if self.class_counts is not None:
            # Calculate adaptive alpha based on class frequency
            total_samples = self.class_counts.sum()
            alpha = total_samples / (self.class_counts + 1e-8)  # Add small epsilon
            alpha = alpha / alpha.sum() * targets.shape[1]  # Normalize
        else:
            alpha = 1.0
            
        # Apply sigmoid to get probabilities
        p = torch.sigmoid(inputs)
        
        # Calculate focal loss with adaptive alpha
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce_loss * ((1 - p_t) ** self.gamma)
        
        if isinstance(alpha, torch.Tensor):
            alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
            loss = alpha_t * loss
            
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
