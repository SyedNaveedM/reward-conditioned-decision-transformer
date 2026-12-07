"""Decision Transformer for discrete-action control (GPT-style, pre-norm).

Architecture used for the reward-conditioned LunarLander experiments.
Class and attribute names are unchanged so existing checkpoints load directly.
"""
import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """
    Implements a standard Transformer encoder block.
    This block consists of a Multi-head Self-Attention layer followed by a Feed-Forward Network (MLP).
    Layer Normalization is applied before each sub-layer (pre-norm architecture), which is common
    and often more stable for training deep transformers.
    """

    def __init__(self, embed_dim, num_heads, dropout):
        """
        Initializes a TransformerBlock.

        Args:
            embed_dim (int): The dimensionality of the input and output embeddings.
            num_heads (int): The number of attention heads in the MultiheadAttention layer.
            dropout (float): The dropout rate to apply for regularization.
        """
        super().__init__()

        # Layer Normalization before the attention layer
        self.ln1 = nn.LayerNorm(embed_dim)
        # Multi-head Self-Attention layer
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        # Layer Normalization before the MLP
        self.ln2 = nn.LayerNorm(embed_dim)

        # Standard two-layer Feed-Forward Network (MLP)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim), # Expand to 4x embedding dimension
            nn.GELU(), # Gaussian Error Linear Unit activation function
            nn.Dropout(dropout), # Dropout for regularization
            nn.Linear(4 * embed_dim, embed_dim), # Project back to embedding dimension
            nn.Dropout(dropout) # Another dropout layer
        )

    def forward(self, x, attn_mask=None):
        """
        Forward pass for the TransformerBlock.

        Args:
            x (torch.Tensor): The input tensor to the block.
            attn_mask (torch.Tensor, optional): An attention mask to prevent attention
                                                to certain positions (e.g., future tokens).

        Returns:
            torch.Tensor: The output tensor after passing through the block.
        """
        # Apply pre-normalization
        x_norm = self.ln1(x)
        # Perform multi-head self-attention.
        # The same tensor `x_norm` is used for query, key, and value in self-attention.
        # `attn_mask` is applied here to control which parts of the sequence can attend to others.
        attn_out, _ = self.attn(x_norm, x_norm, x_norm,
                              attn_mask=attn_mask, need_weights=False)
        # Add residual connection: input + attention_output
        x = x + attn_out

        # Apply pre-normalization before the MLP, then pass through MLP
        # Add another residual connection: input_to_mlp + mlp_output
        x = x + self.mlp(self.ln2(x))
        return x

class DecisionTransformer(nn.Module):
    """
    The main Decision Transformer model architecture.
    It processes sequences of (return-to-go, state, action) tokens
    to predict future actions, conditioned on desired returns.

    Key architectural components:
    1. Token Encoders: Map raw states, actions, and RTGs into a shared embedding space.
    2. Positional and Timestep Embeddings: Provide temporal information to the model.
    3. Transformer Blocks: Stacked Transformer encoder layers for sequence processing.
    4. Causal Masking: Ensures that predictions only depend on past and current information.
    5. Specific Token Ordering: Interleaves RTG, state, and action tokens in the input sequence.
    """

    def __init__(self, state_dim, action_dim, embed_dim, num_layers,
                 num_heads, dropout, max_len, max_timestep):
        """
        Initializes the DecisionTransformer model.

        Args:
            state_dim (int): Dimensionality of the environment's observation space.
            action_dim (int): Number of discrete actions in the environment.
            embed_dim (int): The dimensionality of the token embeddings.
            num_layers (int): Number of TransformerBlock layers.
            num_heads (int): Number of attention heads in each TransformerBlock.
            dropout (float): Dropout rate for regularization.
            max_len (int): The maximum context length (sequence length) the model will process.
            max_timestep (int): The maximum possible timestep value in the environment,
                                used for timestep embeddings.
        """
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.max_len = max_len # This is DT_CONTEXT_LEN

        # --- Token Encoders ---
        # Linear layer to project raw state observations into the embedding space
        self.state_encoder = nn.Linear(state_dim, embed_dim)
        # Embedding layer for discrete actions. Maps each action index to an embedding vector.
        self.action_encoder = nn.Embedding(action_dim, embed_dim)
        # Linear layer to project the scalar return-to-go into the embedding space.
        self.rtg_encoder = nn.Linear(1, embed_dim) # RTG is a scalar, so input dim is 1

        # --- Positional and Timestep Embeddings ---
        # Positional embeddings: Learnable parameters that encode the position of each token
        # within the fixed context window. There are 3 tokens per timestep (RTG, state, action).
        self.pos_emb = nn.Parameter(torch.zeros(1, 3 * max_len, embed_dim))
        # Timestep embeddings: Learnable embeddings for the actual timestep in the episode.
        # This helps the model understand the absolute time progress within a trajectory.
        self.timestep_emb = nn.Embedding(max_timestep, embed_dim)

        # --- Transformer Blocks ---
        # A list of TransformerBlock instances, forming the core of the model.
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Final Layer Normalization after all transformer blocks
        self.ln_f = nn.LayerNorm(embed_dim)
        # Action prediction head: A linear layer that maps the transformer's output
        # for action tokens to action logits (raw scores before softmax).
        self.action_head = nn.Linear(embed_dim, action_dim)

        # Initial dropout layer applied after combining embeddings
        self.dropout = nn.Dropout(dropout)

        # Apply custom weight initialization to all modules in the network
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        Custom weight initialization scheme.
        Initializes linear layers and embeddings with a normal distribution,
        and biases with zeros. LayerNorm weights are initialized to ones and biases to zeros.
        This often helps with training stability and performance in deep networks.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, states, actions, rtgs, timesteps):
        """
        Forward pass of the Decision Transformer.

        Args:
            states (torch.Tensor): Batched sequence of states (batch_size, seq_len, state_dim).
            actions (torch.Tensor): Batched sequence of actions (batch_size, seq_len).
            rtgs (torch.Tensor): Batched sequence of returns-to-go (batch_size, seq_len).
            timesteps (torch.Tensor): Batched sequence of absolute timesteps (batch_size, seq_len).

        Returns:
            torch.Tensor: Predicted action logits for each timestep in the sequence
                          (batch_size, seq_len, action_dim).
        """
        batch_size, seq_len = states.shape[:2]

        # --- Get Token Embeddings ---
        # Encode states, actions, and returns-to-go into the shared embedding space.
        state_embs = self.state_encoder(states)
        action_embs = self.action_encoder(actions)
        # RTG needs an extra dimension for the linear layer (from (B, L) to (B, L, 1))
        rtg_embs = self.rtg_encoder(rtgs.unsqueeze(-1))

        # --- Add Timestep Embeddings ---
        # Get timestep embeddings for all timesteps in the sequence.
        time_embs = self.timestep_emb(timesteps)
        # Add timestep embeddings to each type of token embedding.
        state_embs += time_embs
        action_embs += time_embs
        rtg_embs += time_embs

        # --- Stack Tokens ---
        # Interleave the RTG, state, and action embeddings.
        # The sequence order is crucial for the Decision Transformer:
        # (rtg_1, s_1, a_1, rtg_2, s_2, a_2, ..., rtg_T, s_T, a_T)
        # This allows the model to predict a_t given rtg_t and s_t.
        stacked_inputs = torch.stack(
            (rtg_embs, state_embs, action_embs), dim=2 # Stack along a new dimension (index 2)
        ).reshape(batch_size, 3 * seq_len, self.embed_dim) # Flatten to (B, 3*L, E)

        # --- Add Positional Embeddings ---
        # Add the learnable positional embeddings to the stacked input tokens.
        # This helps the model understand the relative position of tokens within the context window.
        stacked_inputs += self.pos_emb[:, :3 * seq_len, :]

        # Apply initial dropout for regularization
        x = self.dropout(stacked_inputs)

        # --- Create Causal Mask ---
        # Generate a causal attention mask. This mask prevents the transformer
        # from attending to future tokens, ensuring that the prediction for action_t
        # only depends on information up to timestep t (i.e., rtg_t, s_t, a_{t-1}, etc.).
        causal_mask = self._create_causal_mask(3 * seq_len).to(x.device)

        # --- Apply Transformer Blocks ---
        # Pass the input through the stack of TransformerBlocks.
        for block in self.blocks:
            x = block(x, attn_mask=causal_mask)

        # Apply final Layer Normalization
        x = self.ln_f(x)

        # --- Extract Action Predictions ---
        # The action predictions are derived from every third token in the output sequence,
        # starting from the second element (index 1).
        # This corresponds to the output associated with the state embeddings,
        # which are followed by the action to be predicted.
        # The sequence is (RTG, STATE, ACTION, RTG, STATE, ACTION, ...),
        # so STATE tokens are at indices 1, 4, 7, ... (1 + 3k).
        logits = self.action_head(x)
        action_preds = logits[:, 1::3, :] # Select tokens at indices 1, 4, 7, ...

        return action_preds

    def _create_causal_mask(self, seq_len):
        """
        Creates a causal (look-ahead) attention mask.
        This mask is an upper triangular matrix filled with -inf, which
        prevents attention to future tokens during self-attention.

        Args:
            seq_len (int): The total length of the sequence (e.g., 3 * context_len).

        Returns:
            torch.Tensor: A square tensor of shape (seq_len, seq_len) with -inf
                          in the upper triangle and zeros elsewhere.
        """
        # torch.triu creates an upper triangular matrix.
        # diagonal=1 ensures that elements on the main diagonal are also masked (no self-attention).
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        # Fill the upper triangle (where mask == 1) with negative infinity.
        # When applied in attention, exp(-inf) becomes 0, effectively masking out future information.
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
