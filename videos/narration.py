"""Narration for the "four import lines" video.

Each key is one voice clip. The scene plays the animations for a key while
its clip is speaking. Text is written for the ear: "N N" instead of "nn",
"sigh-loo" instead of "silu".
"""

VOICE = "en-US-AndrewNeural"
RATE = "-4%"

SEGMENTS = {
    "intro": (
        "Every PyTorch notebook begins with a few imports. These four lines load "
        "almost everything we need to build our mini Qwen model. Let's take them one at a time."
    ),
    "torch_1": (
        "Import torch loads PyTorch itself. Its central object is the tensor: a grid of "
        "numbers with a shape. This one has two rows and three columns, so its shape is two by three."
    ),
    "torch_2": (
        "You can do maths on the whole grid at once. Multiply it by two, and every number doubles. "
        "Take the mean along each row, and each row collapses into a single number."
    ),
    "torch_3": (
        "In our notebook, a batch of text is a tensor with three dimensions: two sequences, "
        "five tokens in each, and two hundred and fifty six numbers describing every token. "
        "With one call, the whole tensor moves to the GPU, where all of this maths runs in parallel."
    ),
    "nn_1": (
        "The second line imports torch dot N N, shortened to N N. This is where layers with "
        "learnable weights live. N N dot Linear, three to two, connects three inputs to two outputs. "
        "Every connection is one weight: six in total, stored as a two by three matrix."
    ),
    "nn_2": (
        "Push a vector through, and two numbers come out. During training, these weights are "
        "nudged again and again, until the outputs become useful."
    ),
    "nn_3": (
        "N N dot Module is the container for such layers. Our MLP is a Module holding three "
        "Linear layers, and it keeps track of every weight inside. So moving the model to the GPU, "
        "or saving it, just works."
    ),
    "f_1": (
        "The third line imports torch dot N N dot functional, as F. It has the same kind of "
        "operations, but as plain functions, with no weights inside. Numbers go in, numbers come out."
    ),
    "f_2": (
        "F dot sigh-loo bends its input. Negative values are squashed toward zero, "
        "while positive values pass through almost unchanged."
    ),
    "f_3": (
        "F dot softmax turns any list of scores into probabilities that add up to one. "
        "The biggest score gets the biggest share."
    ),
    "f_4": (
        "So the rule is simple. If it has weights to learn, it comes from N N, and you create it once. "
        "If it is pure maths, it comes from F, and you just call it."
    ),
    "dc_1": (
        "The last line is plain Python, not PyTorch. Data class turns a class into a tidy box of "
        "named settings. Our Mini Qwen Config keeps every size of the model in one place."
    ),
    "dc_2": (
        "Every layer reads its sizes from this one object. Want a bigger model? "
        "Change one number, and the whole network follows."
    ),
    "outro": (
        "Four lines, four jobs. Torch gives us tensors. N N gives us layers that learn. "
        "F gives us the maths in between. And data class keeps every size in one place. "
        "Next, we put them to work, and build R M S Norm."
    ),
}
