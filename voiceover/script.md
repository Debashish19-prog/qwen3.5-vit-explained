# Voice-over script: the blog's 9 animations

There is one recording per chapter, 62 in all. A chapter is one of the step buttons under an animation (Image, Size, Grid, …). Save each recording with the name in its heading, for example `fig1_1.wav`, into `voiceover/recordings/`.

**How it will play:** when a reader presses Play, or jumps to a chapter, your recording for that chapter plays. The time after each heading is how long that chapter's animation runs. **You may talk longer: the animation waits for you.** So speak at your natural pace, and don't rush to fit the time.

**How to read the marks**

- `/` a short pause, about half a second
- `//` a longer pause, about one second: let the picture sink in

**Saying the symbols**

- μ "mew", σ "sigma", γ "gamma", β "beta", ω "omega", θ "theta"
- W_Q "W Q", W_K "W K", W_V "W V"
- T2 "T two", T143 "T one-forty-three"

Readers can load their own photo into animations 1–3, so those scripts never name what's in the photo.

---

## Animation 1: cutting the image into patches

### fig1_1 · Image · 1.2 s on screen
Here's our photo.

### fig1_2 · Size · 1.6 s
It's 448 pixels wide / and 448 pixels tall.

### fig1_3 · Grid · 3.2 s
The vision transformer doesn't look at single pixels. // Instead, / it cuts the image into small squares, / called patches.

### fig1_4 · 28 × 28 · 4.2 s
Each patch is 16 by 16 pixels. / 448 divided by 16 is 28, / so we get 28 patches across, / and 28 down. // That's 784 patches in total.

### fig1_5 · Zoom in · 7.2 s
Let's zoom into the very first one. // 16 by 16 / is 256 pixels. // Small enough to hold just one little detail of the picture.

### fig1_6 · Spread apart · 3.6 s
So, / one image / becomes 784 little patches. // And each one will become one token.

---

## Animation 2: three numbers in every pixel

### fig2_1 · Image · 1.2 s
Back to our photo.

### fig2_2 · Pixels · 3.2 s
If we zoom in far enough, / the image breaks into tiny squares. // Those are the pixels.

### fig2_3 · RGB values · 4.8 s
Every pixel stores three numbers: / how much red, / how much green, / and how much blue. // Each one goes from 0 to 255.

### fig2_4 · Three channels · 4.2 s
Now pull those three numbers apart. // We get three images: / one with only the red numbers, / one with only green, / and one with only blue.

### fig2_5 · Patch each channel · 6.8 s
Each of these three images is cut into the same 28 by 28 patches. // So every patch really holds three little 16 by 16 grids of numbers.

### fig2_6 · Spread apart · 2.8 s
Three colours, / 784 patches.

---

## Animation 3: from one patch to a token

### fig3_1 · Two frames · 1.5 s
Here's a twist. // The model is built for video too, / so it expects two frames. // A photo doesn't move, / so we simply use it twice.

### fig3_2 · Pick a patch · 2.9 s
Let's follow one patch: / the one at row 6, / column 16.

### fig3_3 · Pixel values · 8.2 s
Here are its real pixel values. // First, / we make them smaller. // Divide by 255, / and every value lands between 0 and 1. // Then subtract a half / and divide by a half, / and now they sit between minus 1 and 1.

### fig3_4 · Patches on top · 2.6 s
Now we have the same patch twice: / once from each frame.

### fig3_5 · Split R, G, B · 2.2 s
Split each one into its red, / green, / and blue grids.

### fig3_6 · Flatten · 10.4 s
Now we flatten everything into one long list. // Red of the first frame, / row by row. / Then red of the second frame. / Then green, / then blue. // 3 colours, / times 2 frames, / times 16 by 16. // That's 1536 numbers.

### fig3_7 · Result · 5.0 s
So one patch / becomes one list of 1536 numbers. // But this isn't the token yet. / It's what goes into the next step.

### fig3_8 · All patches · 12.8 s
We do the same for every patch. // Notice the order: / the model doesn't go row by row. / It walks through the image in little 2 by 2 blocks. // We'll see why at the very end.

### fig3_9 · Build the matrix · 12.8 s
Stack all 784 lists on top of each other, / and we get one big matrix: / 784 rows, / with 1536 numbers in each.

### fig3_10 · × W + b · 18.0 s
Now the important part. // We multiply by a learned weight matrix, / 1536 by 768, / and add a bias. // Each of the 768 new numbers / is a weighted mix of all 1536 pixel values. // These are the model's real weights. // And out comes a 784 by 768 matrix: / one token for every patch.

### fig3_11 · 3D view · 13.6 s
Let's see it as a block. // The image is the front face: / 28 by 28 patches. // And behind every patch, / 768 numbers run back into the depth. // That's our image, / turned into tokens.

---

## Animation 4: where is each patch?

### fig4_1 · Embeddings · 3.8 s
We now have 784 tokens. // But there's a problem. / Nothing in them says where each patch sits in the image.

### fig4_2 · Position table · 3.8 s
So the model keeps a learned table: / 768 numbers for every spot of a 48 by 48 grid. // We shrink it to our 28 by 28 grid / with bilinear interpolation. // Corner patches copy the table exactly; / the rest blend their four nearest neighbours.

### fig4_3 · Add · 4.4 s
Then we simply add the two, / number by number. // The same for all 784 patches, / and all 768 numbers.

### fig4_4 · Result · 5.0 s
Now every token carries an address: / this is where I am. // Ready for the twelve ViT blocks.

---

## Animation 5: LayerNorm

### fig5_1 · Matrix · 3.0 s
Here are our tokens again: / one row per token, / and the colour shows each value.

### fig5_2 · One token · 1.9 s
Let's take one token: / T2.

### fig5_3 · μ and σ · 5.1 s
First, its mean, mu: / add up all 768 numbers / and divide by 768. // Then sigma, / how spread out they are: / the square root of the average squared distance from the mean.

### fig5_4 · Normalize · 2.3 s
Subtract the mean, / and divide by sigma. // Now the numbers have mean zero / and spread one.

### fig5_5 · γ and β · 1.1 s
Then come two learned lists: / gamma and beta.

### fig5_6 · × γ + β · 11.4 s
Each number is multiplied by its gamma / and shifted by its beta, / one by one. // This lets the model stretch some numbers back up, / if it wants to.

### fig5_7 · Every token · 14.2 s
The result replaces T2. // And we do the same for every token, / each one on its own. // Now no token shouts louder than the others.

---

## Animation 6: Q, K and V for one head

### fig6_1 · Matrices · 2.6 s
Now the tokens start sharing information. // For that, / each head has three learned matrices: / W Q, / W K, / and W V.

### fig6_2 · One token · 2.8 s
Take one token, / T2, / and turn its row into a column.

### fig6_3 · First q number · 5.2 s
Multiply it by the first row of W Q, / number by number. / Add up all 768 products, / then add the bias. // That's the first number of q.

### fig6_4 · All of q · 1.6 s
64 rows / give us 64 numbers.

### fig6_5 · k and v · 3.0 s
Do the same with W K and W V. // Three times, / 768 numbers become 64.

### fig6_6 · Into Q, K, V · 2.2 s
Each finished vector moves into its own matrix: / Q, / K, / and V.

### fig6_7 · Every token · 9.6 s
And again, for every token. // Think of the query as the question a token asks, / the key as its name tag, / and the value as what it shares.

---

## Animation 7: RoPE

### fig7_1 · q and k · 4.2 s
Before the tokens compare questions with name tags, / we rotate q and k, / to build in where each patch is. // Let's follow token T143: / the patch at row 5, / column 15, / counting from zero.

### fig7_2 · Pairs · 2.4 s
Pair each number with the one 32 places later. // That makes 32 pairs, / and each pair is a point in a 2D plane.

### fig7_3 · Speeds ω · 5.6 s
Every pair turns at its own speed, / omega. // The first pair is the fastest; / each next pair is slower. // And the second half of the pairs reuses the same 16 speeds.

### fig7_4 · Angles θ · 5.4 s
The angle is position times speed. // The first 16 pairs use the patch's row; / the last 16 use its column.

### fig7_5 · Rotate · 10.0 s
Now we rotate. // Here's pair 1, / as an arrow. / Turn it by its angle. // Pair 2 turns by a smaller angle. // And the same for all 32 pairs.

### fig7_6 · Unpair · 5.8 s
Put the pairs back into one list of 64. // That's the rotated q. // And k gets exactly the same angles.

### fig7_7 · Every token · 7.6 s
Every token turns by its own row and column. // So when two tokens compare, / the result depends on how far apart they are. // Notice: / v is never rotated.

---

## Animation 8: attention

### fig8_1 · q and k · 8.8 s
To see attention clearly, / let's shrink things down: / 7 patches, / 4 numbers each. // Here are their queries, / one row each. // And their keys, / one column each.

### fig8_2 · Scores · 7.6 s
Every query meets every key: / multiply, / add up, / and divide by 2. // Notice: / the two sky patches score high with each other. // And there's no mask: / every patch can see every other patch.

### fig8_3 · Softmax · 13.8 s
Now softmax turns each row into weights. // Find the biggest score / and subtract it from all of them, / so the numbers stay small. // Raise e to each one, / add them up, / and divide. // Now the row adds up to one.

### fig8_4 · Other rows · 6.8 s
The same for the other six rows.

### fig8_5 · × v · 13.6 s
Now the values: / what each patch passes on. // For patch 1, / take each weight, / times that patch's whole value row. // Add them up, / and that's patch 1's new information.

### fig8_6 · Every patch · 6.6 s
The same for every patch. // Each one is now a mix of the others.

### fig8_7 · X + O · 12.8 s
Finally, / we add this back to the input tokens, / number by number. // So no token forgets what it already knew. // It just gains context from the others.

---

## Animation 9: the MLP

### fig9_1 · LayerNorm · 3.2 s
After attention, / each token goes through LayerNorm again, / with its own gamma and beta.

### fig9_2 · Network · 3.2 s
Then into a small neural network: / 768 inputs, / 3072 hidden neurons, / and 768 outputs.

### fig9_3 · W₁ · 4.2 s
Every hidden neuron adds up all 768 inputs, / each times its own weight, / plus a bias.

### fig9_4 · GELU · 6.0 s
Then GELU. // Positive sums pass through; / negative ones get squashed close to zero. // The same for all 3072 neurons.

### fig9_5 · W₂ · 3.4 s
Each output neuron then adds up all 3072 hidden values, / times its weights.

### fig9_6 · Add back · 5.0 s
And again, / we add the result back to the token. // That's the second residual connection.

### fig9_7 · Every token · 13.0 s
The same network runs on every token, / one at a time. // And that completes one block. // Eleven more just like it / come next.

---

## Recording tips

- **Record everything in one or two sittings**, so your voice sounds the same throughout.
- **Choose a quiet, soft room**: curtains, a bed, a sofa. Avoid empty, echoey rooms.
- **Keep the same 15–20 cm from the mic or phone** every time.
- **Leave a second of silence** at the start and end of each clip. It gets trimmed automatically.
- **Talk to one friend, don't read aloud.** Slower than feels natural is right.
- **Stumbled? Just say the sentence again** and keep going; you can cut it later. Or record a fresh take.
- **WAV is best**, but a phone's voice-memo files work too.
