# Preface

> *[Editorial Note: This book was generated from the YouTube playlist "Building LLMs from Scratch" using an automated pipeline. All technical content is sourced directly from video transcripts. Citations reference the originating video and timestamp. Transitions are editorial and labeled as such.]*

## Contents

- **Chapter 1**: Introduction to Building LLMs from Scratch
- **Chapter 2**: LLM Basics: Understanding the Core Concepts
- **Chapter 3**: Pre-training vs. Fine-tuning LLMs
- **Chapter 4**: Introduction to Transformers
- **Chapter 5**: Understanding GPT-3: Architecture and Capabilities
- **Chapter 6**: Stages of Building an LLM from Scratch
- **Chapter 7**: Coding an LLM Tokenizer from Scratch
- **Chapter 8**: The GPT Tokenizer: Byte Pair Encoding
- **Chapter 9**: Creating Input-Target Data Pairs using Python DataLoader
- **Chapter 10**: Token Embeddings: Representing Meaning Numerically
- **Chapter 11**: The Importance of Positional Embeddings
- **Chapter 12**: The Entire Data Preprocessing Pipeline of Large Language Models (LLMs)
- **Chapter 13**: Introduction to the Attention Mechanism
- **Chapter 14**: Simplified Attention Mechanism
- **Chapter 15**: Coding the Self-Attention Mechanism with Key, Query, and Value Matrices
- **Chapter 16**: Causal Self-Attention Mechanism
- **Chapter 17**: Multi-Head Attention Part 1: Basics and Python Code
- **Chapter 18**: Multi-Head Attention Part 2: Efficient Implementation
- **Chapter 19**: Birds Eye View of the LLM Architecture
- **Chapter 20**: Layer Normalization in the LLM Architecture
- **Chapter 21**: The GELU Activation Function and Feedforward Networks
- **Chapter 22**: Shortcut Connections in LLM Architecture
- **Chapter 23**: Coding the Transformer Block
- **Chapter 24**: Coding the 124 Million Parameter GPT-2 Model
- **Chapter 25**: Coding GPT-2 to Predict the Next Token
- **Chapter 26**: Measuring the LLM Loss Function
- **Chapter 27**: Evaluating LLM Performance on Real Datasets
- **Chapter 28**: Coding the Entire LLM Pre-training Loop
- **Chapter 29**: Temperature Scaling in Large Language Models
- **Chapter 30**: Top-K Sampling
- **Chapter 31**: Saving and Loading PyTorch Model Weights
- **Chapter 32**: Loading Pre-trained Weights from OpenAI GPT-2
- **Chapter 33**: Introduction to LLM Fine-tuning
- **Chapter 34**: Data Loaders for Classification Fine-tuning
- **Chapter 35**: Coding the Model Architecture for LLM Classification Fine-Tuning
- **Chapter 36**: Implementing the Training Loop for Spam Classification
- **Chapter 37**: Introduction to LLM Instruction Fine-tuning
- **Chapter 38**: Data Batching for Instruction Fine-tuning
- **Chapter 39**: Data Loaders in Instruction Fine-Tuning
- **Chapter 40**: Instruction Fine-tuning: Loading Pre-trained LLM Weights
- **Chapter 41**: LLM Fine-tuning Training Loop
- **Chapter 42**: Evaluating Fine-Tuned LLMs
- **Chapter 43**: Recap: Building LLMs from Scratch

---

*Generated: 2026-04-18*



---

# Chapter 1: Introduction to Building LLMs from Scratch
Welcome to the introductory lecture of this series, titled "Build a Large Language Model from Scratch." [Video 1, 00:00–01:48] The primary philosophy guiding this series is to teach everything from the basics, without assuming any prior knowledge, and to delve into the fundamental workings of each concept. [Video 1, 00:00–01:48] [Video 1, 01:28–03:19] This approach aims to build a strong foundation, ensuring learners understand the nuts and bolts of how Large Language Models (LLMs) function. [Video 1, 00:00–01:48] [Video 1, 01:28–03:19] Many individuals learning about this field make the mistake of directly engaging with applications or running code from tutorials without truly understanding the underlying mechanisms of LLMs. [Video 1, 01:28–03:19] This series intends to bridge that gap by guiding you through the process of building an LLM entirely from scratch. [Video 1, 01:28–03:19] The goal is to equip you with the knowledge and confidence to understand these powerful models thoroughly. [Video 1, 14:42–16:04] 

To appreciate the current advancements, consider the state of natural language processing decades ago; for instance, the ELIZA chatbot from the 1960s, designed to act as a therapist, demonstrated very limited conversational capabilities. [Video 1, 02:57–04:38] [Video 1, 04:28–06:12] In contrast, modern LLMs like GPT are exceptionally powerful and sophisticated, capable of providing detailed and useful responses to complex queries. [Video 1, 04:28–06:12] [Video 1, 05:54–07:41] The field of LLMs has seen significant progress, with open-source models increasingly closing the gap with closed-source alternatives. [Video 1, 05:54–07:41] For example, models like Meta's Llama 3.1 now perform at a level comparable to closed-source models such as GPT-4. [Video 1, 05:54–07:41] [Video 1, 07:23–09:08] This increasing availability of information through open-source models makes it an opportune time to learn about their inner workings. [Video 1, 07:23–09:08] 

Generative AI is a broad field that encompasses more than just language; it includes capabilities in video, audio, and 3D model generation. [Video 1, 07:23–09:08] The global generative AI job market is projected to experience substantial growth in the coming years. [Video 1, 08:50–10:35] Many existing online resources focus on building applications on top of LLMs rather than teaching the fundamental process of constructing an LLM from the ground up. [Video 1, 08:50–10:35] [Video 1, 10:18–12:04] This series will reference Sebastian Raschka's book as a guide. [Video 1, 11:44–13:32] The content will be delivered through approximately 35 to 60 videos, transforming the book's material into accessible video lectures. [Video 1, 11:44–13:32] [Video 1, 13:12–14:59] All videos in this series will be provided completely free of charge. [Video 1, 02:57–04:38] [Video 1, 14:42–16:04] By the end of this playlist, the aim is for you to feel confident in interviews, possessing a deep understanding of how to build LLMs from scratch. [Video 1, 14:42–16:04] The course outline will closely follow the table of contents presented in the video. [Video 1, 14:42–16:04]

---

# Chapter 2: LLM Basics: Understanding the Core Concepts


> *[Editorial: Continuing from "Introduction to Building LLMs from Scratch"]*

In this chapter, we explore the fundamental concepts of Large Language Models (LLMs). Building on the philosophy of understanding LLMs from a foundational level, we will cover:

*   The definition and core components of an LLM.
*   The significance of the term "large" in LLMs.
*   The evolution from earlier Natural Language Processing (NLP) models to modern LLMs.
*   The architectural innovation behind LLMs.
*   The relationship between AI, Machine Learning, Deep Learning, and LLMs.
*   The diverse applications of LLMs.

At its simplest form, a Large Language Model (LLM) is a neural network designed to understand, generate, and respond to human-like text [Video 2, 01:30–03:17]. A neural network consists of input data feeding into layers of neurons, with multiple layers stacked together leading to an output layer [Video 2, 02:57–04:46]. The term "neural network" is used because these neurons symbolically represent the circuitry found in the human brain [Video 2, 02:57–04:46]. Deep neural networks, which are characterized by a large number of layers, have demonstrated a wide array of applications, including image detection, text generation, and self-driving cars [Video 2, 02:57–04:46]. LLMs are essentially deep neural networks trained on massive amounts of data to perform specific tasks like understanding, generating, and responding to human-like text, often mimicking human responses [Video 2, 05:53–07:40]. For instance, when interacting with a chatbot like ChatGPT, you can ask it to plan a day, and it will respond in a human-like manner, asking clarifying questions and providing a tailored plan [Video 2, 04:24–06:11]. This ability to understand, generate, and respond to human-like text, and in many cases, respond like humans, is a key characteristic of LLMs [Video 2, 04:24–06:11].

The "large" in Large Language Model refers to the significant number of parameters these models contain [Video 2, 05:53–07:40]. Unlike earlier language models, LLMs possess billions, and sometimes even trillions, of parameters [Video 2, 05:53–07:40]. This scale distinguishes them from previous models, which were not as large in terms of parameters [Video 2, 05:53–07:40].

Earlier Natural Language Processing (NLP) models were typically designed for specific tasks [Video 2, 11:45–13:33]. In contrast, modern LLMs are broad and capable of performing a wide range of generic tasks, making their applications far more extensive than those of earlier models [v02_c009, v02_c010]. For example, writing an email from custom instructions was very difficult for older language models, but it is a trivial task for modern LLMs like ChatGPT [Video 2, 11:45–13:33].

The secret sauce behind the effectiveness of LLMs is the Transformer architecture [v02_c010, v02_c011].

Understanding the hierarchy of related terms is crucial: Artificial Intelligence (AI) is the broadest domain, encompassing any machine exhibiting human-like behavior or intelligence [Video 2, 17:37–19:27]. Under AI comes Machine Learning (ML), which involves machines that learn and adapt based on user interaction [Video 2, 19:05–20:52]. Deep Learning (DL) is a subset of ML that typically involves only neural networks [Video 2, 20:34–22:20]. LLMs are a further subset of Deep Learning, specifically dealing with text [Video 2, 23:29–25:16]. While deep learning can involve modalities like images, LLMs are focused solely on text [Video 2, 23:29–25:16]. Generative AI can be thought of as a mixture of LLMs and deep learning, as it deals with various media modalities beyond text, such as images, audio, and video [v02_c017, v02_c018].

LLMs have a wide range of applications, including creating new content [Video 2, 24:56–26:44]. They can be used as chatbots [Video 2, 26:27–28:13], for machine translation [Video 2, 27:52–29:41], and for generating new text formats like poems, books, media articles, and news articles [Video 2, 27:52–29:41]. Additionally, LLMs can be employed for sentiment analysis [Video 2, 27:52–29:41].

---

# Chapter 3: Pre-training vs. Fine-tuning LLMs


> *[Editorial: Continuing from "LLM Basics: Understanding the Core Concepts"]*

In this chapter, we explore the two fundamental stages of building Large Language Models (LLMs): pre-training and fine-tuning. Building on the foundational concepts of LLMs and their capabilities discussed in previous chapters, we will cover:

*   The concept and purpose of pre-training.
*   The data and computational resources required for pre-training.
*   The evolution of pre-training tasks and their emergent capabilities.
*   The necessity and process of fine-tuning.
*   The different types of fine-tuning and their applications.

Large language models, or LLMs, are created through a two-stage process: pre-training and fine-tuning [Video 3, 01:30–03:18]. Pre-training involves training a model on a large and diverse dataset [Video 3, 01:30–03:18]. This stage is crucial for answering how an LLM can interact so effectively, understand human language, and respond accurately [Video 3, 01:30–03:18]. LLMs are trained on a huge and diverse set of data [v03_c002, v03_c003]. For instance, GPT-3, a precursor to current models, had 175 billion parameters and was trained on a vast corpus of data [Video 3, 02:58–04:45]. This data included 60% from Common Crawl, a massive open repository of internet data, amounting to 410 billion words [Video 3, 02:58–04:45]. Additionally, 20 billion words were sourced from WebText2, which comprises Reddit submissions, blog posts, Stack Overflow articles, and code [Video 3, 04:24–06:11]. Books contributed around 67 billion words, and Wikipedia provided 3 billion words to GPT-3's training [Video 3, 04:24–06:11]. In total, GPT-3 was trained on approximately 300 billion tokens, or words [Video 3, 04:24–06:11].

Initially, LLMs were trained for the task of word completion, where the model predicts the next word in a sequence [v03_c004, v03_c005]. For example, given "The lion is in the dash," the LLM would predict "forest" [Video 3, 05:52–07:39]. A surprising outcome of training on such extensive data for this seemingly simple task was that LLMs could perform a wide range of other tasks without specific training [v03_c005, v03_c006]. These emergent capabilities include translation, answering multiple-choice questions, summarizing text, and sentiment detection [Video 3, 07:21–09:08]. This contrasts with traditional Natural Language Processing (NLP) models, which required separate training for each specific task, such as translation or question answering [Video 3, 07:21–09:08]. Pre-trained models are also referred to as foundational models [v03_c011, v03_c013].

Pre-training is an unsupervised learning task, often called auto-regression, and is performed on raw text, which is text without any labeling information [v03_c014, v03_c016]. The computational cost of pre-training is substantial, requiring significant computational power and units, making it inaccessible for individuals without access to powerful GPUs [Video 3, 17:36–19:25]. The total pre-training cost for GPT-3 alone was estimated at $4.6 million [Video 3, 17:36–19:25]. The steps in building an LLM thus involve collecting huge amounts of data, pre-training the LLM, and then fine-tuning it on specific tasks [v03_c013, v03_c014].

Fine-tuning is the second stage in creating an LLM and serves as a refinement on the pre-training, using a much narrower dataset [Video 3, 11:45–13:33]. Fine-tuning is necessary when a specific response tailored to a company's data or application is required, rather than a generic output [Video 3, 10:16–12:04]. This process allows for the creation of LLMs better suited for specific applications or domains [v03_c008, v03_c009]. Companies like SK Telecom, Harvey (a legal AI tool), and JP Morgan Chase utilize fine-tuning for their specialized applications [v03_c009, v03_c010, v03_c011].

Fine-tuning is typically performed on a labeled dataset [v03_c014, v03_c018]. This labeled data can take various forms. For instruction fine-tuning, instruction-answer pairs are provided, such as a prompt to convert English to French [Video 3, 23:30–25:15]. For classification tasks, a labeled dataset includes text and associated labels, like classifying emails as spam or not spam [v03_c017, v03_c018]. Fine-tuning is essential for production-level applications and for models trained specifically on a company's proprietary data [v03_c017, v03_c019].

---

# Chapter 4: Introduction to Transformers


> *[Editorial: Continuing from "Pre-training vs. Fine-tuning LLMs"]*

In this chapter, we explore the Transformer architecture. Building on the concepts of pre-training and fine-tuning from the previous chapter, we will cover: the historical context of the Transformer, its core components, and key mechanisms like tokenization, vector embeddings, and self-attention.

The Transformer architecture is the secret sauce behind most modern large language models (LLMs) and is a key reason for their popularity [Video 4, 01:29–03:17]. This deep neural network architecture was introduced in the 2017 paper titled "Attention Is All You Need" [Video 4, 01:29–03:17]. This seminal paper has garnered over 100,000 citations, highlighting its significant impact on the field [Video 4, 01:29–03:17]. The GPT architecture, which forms the foundation of models like ChatGPT, is heavily based on the Transformer architecture, though not identical to the original proposal [Video 4, 02:58–04:44].

When the Transformer architecture was first proposed, its primary application was for machine translation tasks, such as converting English text into German or French [v04_c003, v04_c004]. Tasks like text completion, which are now predominant for models like GPT, were not the initial focus [Video 4, 02:58–04:44]. The Transformer mechanism introduced in the paper led to significant advancements in these translation tasks [Video 4, 04:26–06:12]. Later, it was discovered that architectures derived from the Transformer could be used for many other applications [Video 4, 04:26–06:12].

To understand the Transformer's workings, we can examine a simplified schematic that outlines eight key steps [Video 4, 04:26–06:12]. Let's consider an example of translating English text to German, as was the original purpose of the Transformer [Video 4, 05:53–07:41]. The process begins with the input text in English [Video 4, 05:53–07:41].

Step two involves pre-processing the input text, a crucial part of which is tokenization [Video 4, 05:53–07:41]. Tokenization is the process of breaking down sentences into smaller units, such as words or tokens [v04_c005, v04_c006]. This is necessary because entire sentences cannot be directly fed into the model; they must be segmented [Video 4, 05:53–07:41]. Transformers are typically trained on vast amounts of data, often in the form of documents containing many sentences [Video 4, 05:53–07:41]. Each unique token is then assigned a unique ID [v04_c012, v04_c013].

Following tokenization, the next step is vector embedding [v04_c007, v04_c008]. In this stage, tokens are converted into vectorized representations [v04_c007, v04_c008]. These vector embeddings capture the semantic meaning between words, allowing the model to understand relationships and context [v04_c009, v04_c013, v04_c025].

The Transformer architecture is fundamentally composed of two main blocks: the encoder and the decoder [v04_c014, v04_c025, v04_c026]. The primary role of the encoder is to transform the input text into embedding vectors [Video 4, 19:04–20:52]. The decoder's main purpose is to generate the output text using these embedding vectors and any partial output it has already received [v04_c014, v04_c025]. It's important to note that some Transformer-based models, like BERT, utilize only the encoder part [Video 4, 30:48–32:35]. Conversely, GPT models, such as those used in ChatGPT, consist solely of the decoder block and do not have an encoder [v04_c014, v04_c022, v04_c027].

A core component of the Transformer is the self-attention mechanism [v04_c015, v04_c016]. This mechanism enables the model to determine the importance of different words or tokens in relation to each other [v04_c015, v04_c016]. By allowing the model to weigh the significance of various words, self-attention helps capture long-range dependencies within the text [v04_c016, v04_c017, v04_c026]. This capability is crucial for accurately predicting the next word in a sequence, as it considers the broader context from preceding words or even entire sentences [v04_c016, v04_c017, v04_c026].

There are distinct differences between models like BERT and GPT, stemming from their architectural variations [v04_c019, v04_c020, v04_c026, v04_c027]. BERT, which stands for Bidirectional Encoder Representations from Transformers, is designed to predict hidden words within a sentence by masking some words and attempting to reconstruct them, processing the sentence from both left-to-right and right-to-left directions (bidirectional) [v04_c018, v04_c019, v04_c021]. In contrast, GPT (Generative Pre-trained Transformers) focuses on generating new text by predicting the next word in a sequence, processing information primarily from left to right [v04_c018, v04_c020, v04_c027].

It is also essential to clarify the relationship between Transformers and LLMs [v04_c022, v04_c023, v04_c024, v04_c027]. While most modern LLMs are built upon the Transformer architecture, not all Transformers are LLMs; Transformers can be applied to other domains like computer vision [v04_c022, v04_c023]. Furthermore, not all LLMs necessarily use the Transformer architecture; some LLMs might be based on recurrent or convolutional neural network architectures [v04_c023, v04_c024].

Pre-training involves training a model on a large, diverse dataset [Video 4, 00:00–01:48]. Fine-tuning, on the other hand, is a refinement process where the model is trained on a narrower dataset specific to a particular task or domain [Video 4, 00:00–01:48].

---

# Chapter 5: Understanding GPT-3: Architecture and Capabilities


> *[Editorial: Continuing from "Introduction to Transformers"]*

In this chapter, we explore the inner workings and evolution of the Generative Pre-trained Transformer (GPT) series, focusing on GPT-3. Building on our understanding of Transformer architecture and pre-training, we will cover:

*   The historical progression from Transformers to GPT models.
*   The core concepts of generative pre-training and unsupervised learning.
*   The GPT architecture and its differences from the original Transformer.
*   The advancements introduced in GPT-2 and GPT-3, including parameter scale.
*   Key capabilities like zero-shot, one-shot, and few-shot learning.
*   The concept of emergent behavior in large language models.

The journey of GPT models began with the 2017 paper "Attention Is All You Need," which introduced the Transformer architecture [Video 5, 01:30–03:17]. A major breakthrough in this paper was the self-attention mechanism, which captures long-range dependencies in sentences, significantly improving next-word prediction [Video 5, 01:30–03:17]. The original Transformer architecture included both an encoder and a decoder [Video 5, 01:30–03:17]. However, the subsequent GPT architecture, standing for Generative Pre-trained Transformer, notably omitted the encoder, relying solely on a decoder [v05_c002, v05_c018].

The first paper specifically on GPT, published after the Transformer paper, introduced the concept of generative pre-training [Video 5, 01:30–03:17]. This approach leverages unsupervised learning, a shift from the predominantly supervised learning methods in natural language processing at the time [Video 5, 01:30–03:17]. The core idea is that labeled data is scarce, making it challenging to train models adequately [Video 5, 01:30–03:17]. Generative pre-training demonstrates that significant gains can be achieved by training a language model on a diverse corpus of unlabeled text [Video 5, 02:56–04:45]. This method uses the text itself for training, where a sentence is divided into training and testing data, with the model predicting the next word within that same sentence [Video 5, 02:56–04:45]. This is a form of self-supervised learning because the labels are derived from the data itself, eliminating the need for manual labeling [v05_c003, v05_c021]. The training phase is termed "generative" because the model generates the next word [Video 5, 04:25–06:13].

OpenAI highlighted this approach in a blog post on June 11, 2018, titled "Improving Language Understanding with Unsupervised Learning" [Video 5, 04:25–06:13]. Their claim was that combining the Transformer architecture with unsupervised pre-training yielded state-of-the-art results on language tasks using a scalable system [Video 5, 04:25–06:13]. While recognized by researchers, this work was still in its research phase and had not yet entered the commercial domain [Video 5, 04:25–06:13].

In 2019, the paper "Language Models Are Unsupervised Multitask Learners" was released, introducing GPT-2 [Video 5, 05:52–07:41]. This iteration utilized a larger dataset and a generative pre-trained network, releasing models of varying sizes, including one with approximately 1.5 billion parameters (GPT-2 extra large) [Video 5, 05:52–07:41]. This marked a significant step in the scale of large language models and produced very good results at the time [Video 5, 05:52–07:41].

The year 2020 saw the release of GPT-3, a much larger model with 175 billion parameters [Video 5, 07:20–09:09]. GPT-3 was also released in various sizes, including versions with 2.7 billion and 6.7 billion parameters, but the 175 billion parameter version represented a substantial leap in scale [Video 5, 07:20–09:09].

GPT models are trained on next-word prediction tasks, a process known as autoregression [Video 5, 26:25–28:14]. For example, given the input "The lion roars in the," the model predicts the next word, such as "jungle" [Video 5, 26:25–28:14]. In the subsequent round, the predicted word becomes part of the input: "The lion roars in the jungle" [Video 5, 26:25–28:14]. This sequential prediction continues, with the output of one step serving as the input for the next [Video 5, 26:25–28:14]. A token is the fundamental unit of text that the model processes [Video 5, 20:32–22:19]. More complex procedures are used for converting sentences into these tokens, a process called tokenization [Video 5, 19:04–20:53].

Pre-trained models, also referred to as base or foundational models, can be further adapted through fine-tuning [Video 5, 22:01–23:48]. Fine-tuning involves training on a much narrower and specific dataset to enhance performance for production-level tasks [v05_c016, v05_c032].

GPT-3 demonstrated remarkable capabilities in generalization, particularly through zero-shot, one-shot, and few-shot learning [Video 5, 08:49–10:39]. Zero-shot learning is the ability to perform tasks without any specific prior examples [Video 5, 08:49–10:39]. One-shot learning involves the model seeing a single example of the task alongside its description [Video 5, 10:16–12:03]. Few-shot learning, on the other hand, involves learning from a minimum number of examples provided by the user as input [Video 5, 08:49–10:39].

An important concept observed in large models like GPT-3 is emergent behavior, which is the ability of a model to perform tasks it was not explicitly trained to do [v05_c029, v05_c032]. This phenomenon highlights the unexpected capabilities that can arise as models scale in size and are trained on vast amounts of data [Video 5, 41:06–42:51].

It is also important to distinguish between open-source and closed-source language models [Video 5, 23:30–25:17]. While the underlying principles of Transformer architecture and generative pre-training are widely understood, the specific implementations and datasets used for models like GPT-3 are often proprietary.

---

# Chapter 6: Stages of Building an LLM from Scratch


> *[Editorial: Continuing from "Understanding GPT-3: Architecture and Capabilities"]*

In this chapter, we explore the stages involved in building a large language model (LLM) from scratch. Building on the foundational concepts and architectures discussed in previous chapters, we will cover:

*   **Stage One: Building Blocks**
*   **Stage Two: Pre-training**
*   **Stage Three: Fine-tuning**

We will break down the playlist into three distinct stages to provide a detailed understanding of how LLMs are constructed [Video 6, 01:28–03:18].

### Stage One: Building Blocks

Stage one focuses on the essential building blocks required for an LLM [Video 6, 02:56–04:44]. This stage involves data pre-processing and sampling, understanding the attention mechanism, and comprehending the LLM architecture [Video 6, 02:56–04:44].

**Data Preparation and Sampling**

Within data preparation and sampling, we will first cover tokenization, which involves breaking down sentences into individual tokens, where a token is a unit of a sentence [v06_c003, v06_c004]. Following tokenization, we will delve into vector embedding, transforming each word into a high-dimensional vector space to capture semantic meaning between words [Video 6, 04:25–06:11]. Words with similar meanings will be positioned closer together in this vector space [Video 6, 04:25–06:11]. We will also learn about positional encoding, which is crucial for providing the pre-training model with information about the order of words in a sentence [Video 6, 04:25–06:11]. Finally, we will learn how to construct batches of data from a large dataset for efficient training [v06_c004, v06_c005]. This includes understanding the next word prediction task, the concept of context, and how to feed data in batches to the LLM [Video 6, 05:52–07:40].

**Attention Mechanism**

We will then explore the attention mechanism, understanding concepts such as multi-head attention, masked multi-head attention, positional encoding, input embedding, and output embedding [Video 6, 05:52–07:40]. The attention mechanism gives the LLM selective access to the entire input sequence when generating output, allowing it to understand the importance of words not just in the current sentence but also in previous ones [Video 6, 16:08–17:55].

**LLM Architecture**

Finally, we will examine the LLM architecture, including how to stack different layers and where to position the attention head [v06_c003, v06_c005]. Understanding these components prepares us for the next stage [Video 6, 05:52–07:40].

### Stage Two: Pre-training

Stage two is dedicated to pre-training the large language model on an underlying unlabeled dataset to create a foundational model [v06_c006, v06_c007, v06_c009]. This involves writing the code to train the LLM architecture that has been constructed [Video 6, 05:52–07:40]. The training procedure includes breaking down the dataset into epochs, computing gradients, and updating parameters [Video 6, 07:20–09:09]. We will also cover model evaluation, including text generation, training and validation losses, and implementing functions to save and load LLM weights [Video 6, 07:20–09:09].

### Stage Three: Fine-tuning

Stage three involves fine-tuning the pre-trained large language model for specific applications using labeled data [v06_c007, v06_c008]. This stage enables the development of specialized applications such as building a text classifier (e.g., spam detection) or a chatbot that answers queries [v06_c007, v06_c008].

During pre-training on unlabeled data, the model develops emergent properties, meaning it can perform tasks like text classification, translation, and summarization, even though it was only trained to predict the next word [v06_c009, v06_c013]. The Transformer architecture, with its attention mechanism, is the core innovation behind LLMs [Video 6, 14:42–16:28]. While the original Transformer had an encoder and a decoder, models like GPT utilize a decoder-only architecture [Video 6, 16:08–17:55]. The evolution of GPT models, from GPT in 2018 to GPT-4, showcases the rapid advancement in LLM capabilities [v06_c012, v06_c013].

---

# Chapter 7: Coding an LLM Tokenizer from Scratch


> *[Editorial: Continuing from "Stages of Building an LLM from Scratch"]*

In this chapter, we explore the fundamental process of tokenization and build a tokenizer from scratch. Building on the foundational concepts of data preparation for LLMs introduced in previous stages, we will cover:

*   The definition and importance of tokenization.
*   The steps involved in preparing input text for LLMs.
*   Implementing tokenization using Python and regular expressions.
*   Creating a vocabulary and assigning token IDs.
*   Understanding special tokens like UNK, BOS, EOS, and padding tokens.
*   Implementing encoder and decoder methods for tokenization.

Building a large language model typically proceeds in three stages [Video 7, 01:29–03:16]. Stage one involves understanding the basic mechanisms of an LLM, including data preparation, attention mechanisms, and the LLM architecture [Video 7, 01:29–03:16]. Stage two focuses on pre-training and building the foundational model, encompassing the training loop, model evaluation, and loading pre-trained weights [Video 7, 01:29–03:16]. Stage three involves fine-tuning the model on smaller, specific datasets to create useful applications [Video 7, 01:29–03:16]. This lecture delves into the first aspect of stage one: data preparation and sampling [Video 7, 01:29–03:16].

Tokenization is the crucial first step in the data preparation pipeline for LLMs [v07_c001, v07_c002]. At its most basic, tokenization is the process of breaking down a sentence into individual words [Video 7, 00:00–01:47]. However, for building LLMs, this process is more detailed [Video 7, 00:00–01:47]. Input text is not fed directly into an LLM; it must first be tokenized into individual tokens [v07_c003, v07_c005]. After tokenization, these tokens are converted into token IDs [v07_c003, v07_c004]. The final step before feeding data into the LLM is converting these token IDs into vector embeddings, a topic for a separate lecture [v07_c003, v07_c005].

The process of tokenization can be broadly broken down into three steps [Video 7, 02:57–04:44]. The first step is to split the text into individual word and subword tokens [v07_c003, v07_c004]. The second step is converting these tokens into token IDs [v07_c003, v07_c004]. The third step, which is not covered in this lecture, involves encoding these token IDs into vector representation as part of vector embedding [Video 7, 02:57–04:44].

Let's consider an example of tokenization [Video 7, 04:25–06:11]. Given the input text "This is an example", the first step is to split it into individual tokens: "This", "is", "an", "example" [Video 7, 04:25–06:11]. The second step is to convert each token into a unique token ID [Video 7, 04:25–06:11]. For instance, "This" might be assigned token ID 14013, "is" token ID 2011, "an" token ID 302, and "example" token ID 1134 [Video 7, 04:25–06:11]. Each unique token is mapped to a unique integer called a token ID [Video 7, 64:32–66:21]. These token IDs are then converted into token embeddings or vector embeddings, which are fed as input data to the LLM [Video 7, 05:52–07:40].

To implement tokenization, we can use Python's built-in 're' library, which allows us to split text into tokens using regular expressions [v07_c009, v07_c010, v07_c011, v07_c014, v07_c015]. For example, we can use the whitespace pattern '\s' to split text [Video 7, 13:13–15:01]. Decisions must be made about handling whitespace; it can be removed to reduce computational requirements, or kept if the model is sensitive to text structure, such as in programming code where indentation is significant [v07_c012, v07_c013].

A vocabulary is created by collecting all unique tokens from the pre-processed text [Video 7, 64:32–66:21]. This vocabulary acts as a dictionary, mapping tokens to their corresponding token IDs [Video 7, 64:32–66:21]. When encountering a word not present in the vocabulary, an unknown token, often represented as 'UNK', is used [v07_c031, v07_c046].

Special tokens are also important in tokenization [v07_c041, v07_c046]. The Begin Of Sentence (BOS) token signifies the start of a text, indicating where a piece of context begins [Video 7, 58:40–60:30]. The End Of Sentence (EOS) token is positioned at the end of a text and is useful for concatenating multiple unrelated texts [Video 7, 58:40–60:30]. The padding token is used when training LLMs with batch sizes larger than one; shorter texts in a batch are extended to the length of the longest text using this token to ensure uniform batch length [Video 7, 58:40–60:30]. The end of text token can also be used to separate multiple text sources fed to the encoder [Video 7, 66:00–67:48].

We can implement an encoder method that converts sample text into tokens and then assigns token IDs based on the vocabulary [Video 7, 30:48–32:36]. Conversely, a decoder method performs the reverse mapping: starting with token IDs, it converts them into individual tokens and then reconstructs the original text [Video 7, 30:48–32:36]. A decoder is essentially a reverse mapping of the vocabulary [Video 7, 30:48–32:36].

For demonstration purposes, we will use the book "The Verdict" by Edith Wharton, published around 1908, as our dataset [v07_c005, v07_c006].

---

# Chapter 8: The GPT Tokenizer: Byte Pair Encoding


> *[Editorial: Continuing from "Coding an LLM Tokenizer from Scratch"]*

In this chapter, we explore Byte Pair Encoding (BPE) as a sophisticated tokenization scheme crucial for modern LLMs. Building on our understanding of tokenization from previous chapters, we will cover:

*   The limitations of word-based and character-based tokenization.
*   The principles of subword-based tokenization.
*   How Byte Pair Encoding (BPE) works as a subword tokenization algorithm.
*   The application of BPE in LLMs like GPT-2 and GPT-3.
*   Practical implementation of BPE tokenization using the `tiktoken` library.

Byte Pair Encoding (BPE) is a vital subword tokenization algorithm that powers modern LLMs such as GPT-2 and GPT-3 [v08_c001, v08_c002]. While often not deeply explained, understanding BPE is essential for comprehending how these models process text [Video 8, 00:00–01:50]. Tokenization algorithms can be broadly categorized into three types: word-based, subword-based, and character-based [Video 8, 01:29–03:16].

In word-based tokenization, each word in a sentence is treated as a single token [Video 8, 02:57–04:44]. For instance, the sentence "my hobby is playing cricket" would be tokenized into "my", "hobby", "is", "playing", and "cricket" [Video 8, 02:57–04:44]. A significant drawback of this approach is the problem of out-of-vocabulary (OOV) words – words not present in the model's vocabulary [v08_c003, v08_c004]. When an LLM encounters an OOV word during inference, it struggles to process it, often leading to errors [Video 8, 04:25–06:12]. Furthermore, word-based tokenization fails to capture the semantic similarity between related words, such as "boy" and "boys", treating them as entirely separate tokens [Video 8, 04:25–06:12].

Character-based tokenization, on the other hand, considers individual characters as tokens [Video 8, 05:53–07:40]. For the sentence "my hobby is playing cricket", the tokens would be 'm', 'y', ' ', 'h', 'o', 'b', 'b', 'y', etc. [Video 8, 05:53–07:40]. This method effectively solves the OOV problem because any word can be represented as a sequence of characters, and it results in a very small vocabulary size, as the number of characters in a language is finite [Video 8, 07:22–09:09]. However, character-based tokenization leads to a loss of word meaning and generates extremely long token sequences, which can be computationally inefficient [Video 8, 08:48–10:34].

Subword-based tokenization offers a hybrid approach that addresses the limitations of both word-based and character-based methods [Video 8, 10:17–12:03]. This strategy aims to capture root word meanings while efficiently handling rare words [v08_c008, v08_c009]. The core principles of subword-based tokenization are: 1. Frequently used words should ideally remain as single tokens. 2. Rare words should be split into smaller, meaningful subword units [Video 8, 11:44–13:31]. This approach ensures that common words are represented efficiently, and less common words are broken down into components that the model can understand [Video 8, 22:00–23:48].

Byte Pair Encoding (BPE) is a prominent subword tokenization algorithm that originated as a data compression technique in 1994 [v08_c011, v08_c012]. The BPE algorithm works by iteratively scanning the data and replacing the most frequent pair of consecutive bytes (or characters/subwords) with a new, unused byte (or symbol) [v08_c012, v08_c013, v08_c014]. This process continues until a desired vocabulary size is reached or no more frequent pairs can be found [Video 8, 20:32–22:20]. In the context of LLMs, BPE merges frequent character sequences to form subword tokens, effectively capturing common word stems and affixes, such as recognizing "old" and "est" within "oldest" [v08_c019, v08_c020, v08_c021, v08_c022, v08_c023, v08_c024, v08_c025]. This ensures that common words are represented as single tokens, while rare or unknown words are broken down into known subword units, thus solving the OOV problem [v08_c016, v08_c034].

The BPE tokenizer used in GPT-2, for example, has a vocabulary size of 50,257 tokens [Video 8, 44:00–45:48]. This vocabulary includes a special "end of text" token, which is assigned the highest token ID, 50,256 [v08_c031, v08_c033].

We can utilize the `tiktoken` library, developed by OpenAI, to work with BPE tokenizers [Video 8, 41:05–42:54]. To instantiate the BPE tokenizer for GPT-2, we use `tokenizer = ticktoken.get_encoding("gpt2")` [Video 8, 41:05–42:54]. This tokenizer can then be used to convert text into a sequence of token IDs via the `encode` method: `token_ids = tokenizer.encode(text)` [Video 8, 42:32–44:24]. Conversely, token IDs can be decoded back into human-readable text using the `decode` method: `decoded_text = tokenizer.decode(token_ids)` [v08_c030, v08_c033]. The "end of text" token is a special token used to delineate entire documents or signify the conclusion of a text segment [v08_c030, v08_c031, v08_c033].

---

# Chapter 9: Creating Input-Target Data Pairs using Python DataLoader


> *[Editorial: Continuing from "The GPT Tokenizer: Byte Pair Encoding"]*

In this chapter, we explore the creation of input-target data pairs for training Large Language Models (LLMs). Building on the concepts of tokenization from previous chapters, we will cover:

*   The nature of input-target pairs in LLMs.
*   The auto-regressive and self-supervised learning paradigms.
*   Implementing a data loader with a sliding window approach.
*   Understanding context size, vocabulary, and batch processing.

Before data is fed into an LLM for training, it undergoes a data pre-processing stage [Video 9, 00:00–01:49]. This stage begins with tokenization, followed by vector embeddings, and finally, the training process [Video 9, 00:00–01:49]. A crucial step before creating vector embeddings is understanding how to create input-target pairs, also known as input-output pairs [Video 9, 01:28–03:16]. Unlike classification or regression tasks where inputs and outputs are explicitly defined, LLMs utilize a specific technique for pair creation [Video 9, 01:28–03:16].

For instance, consider the sentence "LLMs learn to predict one word at a time" [Video 9, 02:57–04:44]. In this text sample, blocks of text marked in blue serve as the input to the LLM, while the red-marked block represents the target or output the LLM must learn [Video 9, 02:57–04:44]. The LLM's prediction task during training is to predict the next word that follows the input block [Video 9, 07:21–09:07]. During the training process, all words past the target are masked out [Video 9, 07:21–09:07].

In the first iteration, the input might be "LLM", and the target is "learn" [Video 9, 02:57–04:44]. In the second iteration, "learn", which was the output, becomes part of the input, and the target is "to" [Video 9, 02:57–04:44]. This iterative process continues, where the output of one iteration becomes an input for the next [v09_c003, v09_c004, v09_c005]. This characteristic makes the model auto-regressive [Video 9, 05:52–07:40].

This approach is also a form of self-supervised learning, or can be considered unsupervised learning, because the sentence structure itself is used to determine the input and output, eliminating the need for manual labeling [Video 9, 05:52–07:40]. This contrasts with tasks like image classification, which require explicit labeling of data [Video 9, 05:52–07:40].

We will implement a data loader that fetches these input-target pairs using a sliding window approach [Video 9, 08:49–10:36]. A vocabulary is essentially a dictionary that maps tokens into token IDs [v09_c008, v09_c009]. An encoder takes text and converts it into these token IDs [Video 9, 10:17–12:06].

One intuitive way to create input-target pairs for next-word prediction is to use two variables, X and Y, where X holds the input tokens and Y holds the targets, which are the input tokens shifted by one position [Video 9, 13:12–15:02]. The context length determines how many words are provided as input for the model's prediction [v09_c011, v09_c012]. For example, if the context size is four, the input X could be the first four tokens (1, 2, 3, 4), and the target Y would be the next four tokens (2, 3, 4, 5) [Video 9, 16:08–17:56]. The output length is always one word, but the input context length can be chosen [Video 9, 04:26–06:12].

We can also create multiple prediction tasks from a single pair [Video 9, 17:38–19:24]. For instance, with an input of tokens [1, 2, 3, 4, 5] and a context size of 4, the target Y can be [2, 3, 4, 5, 6] [Video 9, 17:38–19:24]. This means the model predicts token 2 based on input [1, 2, 3, 4], token 3 based on [1, 2, 3, 4, 5], and so on [Video 9, 17:38–19:24].

When creating these pairs, we can use a sliding window approach with a specified stride [v09_c014, v09_c025]. The stride determines how much the window slides forward after creating a pair [Video 9, 35:13–37:00]. For example, if we have a sequence of tokens [1, 2, 3, 4, 5, 6, 7, 8] and a context size of 4, with a stride of 1, the first input-target pair would be X=[1, 2, 3, 4], Y=[2, 3, 4, 5] [Video 9, 19:04–20:54]. The next pair, with a stride of 1, would be X=[2, 3, 4, 5], Y=[3, 4, 5, 6] [Video 9, 19:04–20:54].

If the stride is 2, the first pair remains X=[1, 2, 3, 4], Y=[2, 3, 4, 5] [Video 9, 20:33–22:19]. However, the next input-target pair would be X=[3, 4, 5, 6], Y=[4, 5, 6, 7], skipping the intermediate tokens [Video 9, 20:33–22:19]. This sliding window approach allows us to generate multiple input-target pairs from a single sequence of tokens [v09_c014, v09_c015].

These input and target sequences are then converted into tensors [Video 9, 23:29–25:17]. A tensor can be thought of as a multi-dimensional array [Video 9, 23:29–25:17]. For example, if we have a sequence of tokens [1, 2, 3, 4, 5] and a context size of 4, the input tensor X would represent [1, 2, 3, 4] and the target tensor Y would represent [2, 3, 4, 5] [Video 9, 24:56–26:44].

When creating batches of data, the batch size determines how many such input-target pairs are processed at once before the model's parameters are updated [v09_c030, v09_c037]. The `num_workers` parameter is used for parallel processing across different CPU threads [Video 9, 42:32–44:21].

We can implement a custom PyTorch `Dataset` class to handle this data loading [Video 9, 26:26–28:12]. This class would typically override `__len__` to return the total number of samples and `__getitem__` to fetch a single input-target pair [Video 9, 27:54–29:40]. The `__getitem__` method would extract a slice of the tokenized text based on the context length and stride to create the input and target tensors [Video 9, 29:20–31:11].

For instance, given a sequence of token IDs, `__getitem__` could return `self.input_ids[idx : idx + self.context_length]` as the input and `self.input_ids[idx + 1 : idx + self.context_length + 1]` as the target [Video 9, 30:48–32:38]. The `idx` would be incremented by the stride in each step [Video 9, 32:16–34:06].

This custom `Dataset` can then be wrapped in a PyTorch `DataLoader` [Video 9, 33:45–35:32]. The `DataLoader` handles batching, shuffling, and parallel loading using the specified `batch_size` and `num_workers` [v09_c030, v09_c037]. This setup efficiently prepares the input-target pairs for training the LLM [v09_c007, v09_c024].

---

# Chapter 10: Token Embeddings: Representing Meaning Numerically


> *[Editorial: Continuing from "Creating Input-Target Data Pairs using Python DataLoader"]*

In this chapter, we explore token embeddings. Building on the concepts of tokenization and the overall LLM workflow, we will cover:

*   The necessity of token embeddings beyond simple token IDs.
*   How token embeddings capture semantic relationships in language.
*   The mechanics of creating and using token embeddings in LLMs.

Token embeddings, also referred to as vector embeddings or word embeddings, are a crucial step in processing text for large language models [Video 10, 00:00–01:47]. While calling them vector embeddings is acceptable, the term "word embeddings" is not entirely accurate because tokens can represent words, subwords, or even individual characters, making "token" a broader and more precise term [Video 10, 00:00–01:47]. The typical workflow for LLMs involves several stages: first, the input text is broken down into tokens through a process called tokenization [v10_c001, v10_c002]. Subsequently, these tokens are converted into numerical representations known as token IDs [Video 10, 01:29–03:16]. The critical third step involves transforming these token IDs into token embeddings, which then serve as the input for training the LLM [Video 10, 01:29–03:16].

Simply assigning random numbers or token IDs to each word fails to capture the inherent semantic meaning and relationships between words [Video 10, 04:26–06:12]. For instance, while "cat" and "kitten" are semantically related, their assigned token IDs do not reflect this connection [Video 10, 04:26–06:12]. This is analogous to how convolutional neural networks excel in image processing by encoding the spatial relationships between pixels, rather than just treating pixel values as a flat vector [Video 10, 05:53–07:41]. Similarly, for text, we need to exploit the fact that words carry meanings and that some words are closer in meaning to others, such as "cat" and "kitten" or "dog" and "puppy" [v10_c005, v10_c006].

One-hot encoding, another method for representing words numerically, also falls short in capturing semantic relationships [Video 10, 07:22–09:08]. The question then arises: what if every word could be encoded as a vector, where the dimensions of these vectors are determined by features [Video 10, 08:49–10:36]? This approach allows for the transformation of each word into a vector, for example, a 300-dimensional vector [Video 10, 17:37–19:24]. Such vector representations can indeed capture semantic meaning [Video 10, 13:12–15:01]. A compelling illustration of this is the concept of vector arithmetic, where operations like "king" + "woman" - "man" should ideally result in "queen" [Video 10, 20:34–22:19]. Furthermore, vector similarity can indicate relatedness, as seen with pairs like "woman" and "man," "king" and "queen," or "uncle" and "aunt" [Video 10, 22:02–23:47]. The magnitude of the difference between two vectors can serve as an indicator of how close or distant the words are in their meaning [Video 10, 24:58–26:43].

In practice, an embedding layer is used to create these token embeddings [Video 10, 36:42–38:27]. This layer's weights are typically initialized with random values [Video 10, 30:48–32:36]. The embedding layer functions as a lookup table, storing embeddings for a fixed dictionary size [Video 10, 38:11–39:56]. When a token ID is provided, the embedding layer retrieves the corresponding row from its weight matrix, effectively performing a lookup operation [Video 10, 42:32–44:20]. This weight matrix is referred to as the embedding layer weight matrix [Video 10, 29:22–31:07]. While a standard neural network linear layer (torch.nn.linear) could theoretically perform the same function, an embedding layer is significantly more computationally efficient because it avoids unnecessary multiplications with zeros that would occur in a linear layer [Video 10, 52:48–54:35]. The embedding layer's weight matrix can be accessed using `embedding_layer.weight` [Video 10, 39:41–41:23]. It is also important to note that the positioning of tokens within a sentence, or positional embeddings, also matters significantly for understanding context [Video 10, 58:40–60:28].

---

# Chapter 11: The Importance of Positional Embeddings


> *[Editorial: Continuing from "Token Embeddings: Representing Meaning Numerically"]*

In this chapter, we explore the crucial role of positional embeddings in Large Language Models (LLMs). Building on our understanding of token embeddings from the previous chapter, we will cover:

*   The necessity of positional information in sequence data.
*   Different approaches to positional embedding, including absolute and relative methods.
*   How positional embeddings are combined with token embeddings to form input embeddings.
*   A practical implementation of positional embeddings.

We begin by revisiting the process of preparing text for LLMs [Video 11, 00:00–01:48]. After an input text is converted into tokens through a process like tokenization, these tokens are assigned unique IDs [Video 11, 01:30–03:17]. The next critical step, covered in the previous lecture, is token embedding, where these token IDs are transformed into vectors [Video 11, 01:30–03:17]. This conversion retains the semantic meaning between different words, ensuring that related words like 'dog' and 'puppy' have similar vector representations [Video 11, 01:30–03:17]. Every token is converted into a vector in a higher dimensional space [Video 11, 02:57–04:43].

However, relying solely on token embeddings presents a significant limitation: it fails to capture the order of tokens within a sequence [Video 11, 02:57–04:43]. For instance, consider the sentences "the cat sat on the mat" and "on the mat the cat sat" [Video 11, 02:57–04:43]. The token 'cat' appears in both sentences, and its token ID would be converted into the same vector representation regardless of its position [v11_c003, v11_c004]. This means that without additional information, the LLM would not understand that the position of a token can drastically alter the meaning of a sentence [Video 11, 05:53–07:39]. The token embedding layer, as previously discussed, maps the same token ID to the same vector representation, irrespective of its position in the input sequence [Video 11, 04:26–06:11]. Consequently, the same token ID results in identical embedding vectors, failing to exploit the full information present in sentences where position is paramount [Video 11, 05:53–07:39].

To address this, it is extremely important to inject additional information about the position of tokens into the LLM [Video 11, 05:53–07:39]. This is where positional encoding, or positional embedding, becomes essential [Video 11, 05:53–07:39]. Positional embedding is added to the token's embedding to convey its exact location [Video 11, 07:21–09:07]. This injection of positional information, along with semantic meaning, is vital for LLMs to understand the order and relationships between tokens, leading to more accurate predictions [v11_c005, v11_c011].

There are primarily two approaches to positional embedding: absolute and relative [v11_c006, v11_c010]. Absolute positional embedding assigns a unique embedding for each position in the input sequence, which is then added to the token's embedding to convey its exact location [v11_c006, v11_c007, v11_c008]. This means that for each position in the input sequence, a unique embedding is added to the token's embedding [Video 11, 07:21–09:07]. For example, the first token will have a specific positional embedding added, the second token will have a different one, and so on, up to the maximum sequence length [v11_c007, v11_c008].

In contrast, relative positional embedding focuses on the relative distance or the distance between the tokens rather than their absolute position [v11_c009, v11_c010]. This approach can sometimes generalize better to sequences of varying lengths [Video 11, 13:13–14:59]. Both absolute and relative positional embeddings help LLMs understand the order and relationship between tokens, leading to more accurate predictions [Video 11, 14:40–16:29]. Absolute positional encoding is generally preferred for sequence generation tasks [Video 11, 14:40–16:29].

The final embeddings that are fed into the LLM are known as input embeddings [v11_c008, v11_c009, v11_c032]. These input embeddings are created by adding the token embeddings and the positional embeddings [Video 11, 45:29–47:16]. This combination ensures that the model receives information about both the semantic meaning of a token and its position within the sequence [v11_c008, v11_c009].

To implement this, we can utilize the `torch.nn.embedding` module [v11_c016, v11_c032]. We first create a tensor representing the positions, for example, using `torch.arange(max_length)` to generate a sequence of numbers from 0 up to `max_length` [Video 11, 39:36–41:24]. This tensor of positions is then passed through an embedding layer, similar to how token IDs are processed, to obtain positional embeddings [v11_c027, v11_c028]. These positional embeddings are then added to the token embeddings [v11_c031, v11_c032]. This addition can be performed using broadcasting operations if the shapes of the token embeddings and positional embeddings are compatible [v11_c029, v11_c030, v11_c031]. The resulting sum forms the input embeddings that are fed into the subsequent layers of the LLM [Video 11, 45:29–47:16].

---

# Chapter 12: The Entire Data Preprocessing Pipeline of Large Language Models (LLMs)


> *[Editorial: Continuing from "The Importance of Positional Embeddings"]*

In this chapter, we explore the data preprocessing pipeline for Large Language Models (LLMs). Building on the foundational stages of LLM development, we will cover:

*   The definition and importance of data preprocessing.
*   The four fundamental steps of data processing for LLMs.
*   An in-depth look at tokenization, including word-based tokenization.
*   The creation and significance of token embeddings.
*   The role of positional embeddings.
*   The calculation of input embeddings.

Data preprocessing refers to the entire procedure of processing data before it is fed as input to an LLM [Video 12, 00:00–01:50]. This is a fundamental building block for a strongly performing LLM [Video 12, 00:00–01:50]. While LLMs deal with text, sentences, paragraphs, and documents, this raw data cannot be directly given as input and needs further processing [Video 12, 00:00–01:50]. The question of how to transform this data so it can serve as input to an LLM is answered in four fundamental steps [Video 12, 00:00–01:50]. These steps are necessary before any sentence is transformed into a form suitable for an LLM [Video 12, 00:00–01:50].

The four fundamental steps are tokenization, token embeddings, positional embeddings, and the creation of input embeddings [Video 12, 01:28–03:16]. Tokenization is the first step [Video 12, 01:28–03:16]. Token embeddings are the second step [Video 12, 01:28–03:16]. Positional embeddings are the third step [Video 12, 01:28–03:16]. The fourth step is creating input embeddings, which then serve as inputs to the LLM [Video 12, 01:28–03:16]. Input embeddings are the summation of token embeddings and positional embeddings [Video 12, 01:28–03:16].

Tokenization itself can be broken down into three parts: word-based tokenizer, subword-based tokenizer, and character-based tokenizer [Video 12, 01:28–03:16]. The subword-based tokenizer has many types, with the Byte Pair Encoder being one of them, and is used by GPT models [Video 12, 01:28–03:16]. Token embeddings involve converting token IDs into vectors [Video 12, 01:28–03:16]. Positional embeddings involve encoding information about the position [Video 12, 01:28–03:16].

Building an LLM involves three stages: stage one for building the basics, stage two for pre-training, and stage three for fine-tuning [Video 12, 02:56–04:47]. This lecture focuses on stage one, specifically data preparation and sampling [Video 12, 02:56–04:47]. We will start with tokenization, initially focusing on word-based tokenization [Video 12, 02:56–04:47]. While GPT models use subword-based tokenizers, constructing a word-based tokenizer from scratch helps build intuition [Video 12, 02:56–04:47].

Very simply speaking, word-based tokenization is just converting the entire dataset into chunks of words [Video 12, 02:56–04:47]. The aim is to take text and break it down into words [Video 12, 02:56–04:47]. To implement this, we first read the dataset, for example, a book [Video 12, 04:25–06:14]. After reading the raw text, we can check the total number of characters and print a portion of the text to verify it has been read correctly [Video 12, 04:25–06:14]. For educational purposes, a single book is sufficient, but actual LLMs process millions of articles and hundreds of thousands of books [Video 12, 05:54–07:41]. The process can be scaled up to larger datasets [Video 12, 05:54–07:41].

The next step is to split the text to obtain a list of tokens [Video 12, 05:54–07:41]. We can use Python's regular expression library for this [Video 12, 05:54–07:41]. A simple approach is to split the text based on whitespace characters [Video 12, 05:54–07:41]. However, simple word-based tokenization using whitespace splitting can lead to issues like punctuation being part of a word token and whitespace characters becoming separate tokens, which is undesirable for LLMs [Video 12, 07:21–09:07]. To improve tokenization, it's recommended to split on punctuation and special characters and avoid treating whitespace characters as separate tokens [Video 12, 08:48–10:37].

After obtaining tokens, they are converted into token IDs [Video 12, 13:13–14:59]. This involves removing duplicates, arranging unique tokens alphabetically, and assigning an integer ID starting from zero to each token, forming a vocabulary [Video 12, 13:13–14:59]. The vocabulary acts as a dictionary mapping each unique token to a unique integer, the token ID [Video 12, 13:13–14:59]. Special tokens are also important, such as an unknown token, which maps to an unknown word ID if a word is not in the vocabulary [Video 12, 22:01–23:48]. Another crucial token is the end-of-text token [Video 12, 22:01–23:48].

A tokenizer class should include an encode method to convert text to token IDs and a decode method to convert token IDs back to text [Video 12, 16:10–17:55]. The maximum length of input an LLM sees at one time is its context size, determining how many tokens it processes to predict the next word [Video 12, 49:53–51:42]. The stride determines how much we move from one input batch to the next [Video 12, 57:14–59:00]. The batch size refers to how many input batches are processed simultaneously before updating parameters [Video 12, 60:10–61:55].

Token embeddings are vectors that can capture semantic meaning [Video 12, 67:28–69:15]. The embedding layer is a matrix [Video 12, 68:56–70:45]. This embedding layer matrix can be thought of as a lookup table where passing in a token ID retrieves the corresponding embedding vector [Video 12, 74:48–76:35]. Positional embeddings are vectors that encode information about the position [Video 12, 92:25–94:12]. Absolute positional encoding adds a unique embedding vector to the token embedding for each position in the input sequence [Video 12, 83:36–85:25]. Relative positional encoding emphasizes the relative position or distance between tokens [Video 12, 85:05–86:52]. Input embeddings are the sum of token embeddings and positional embeddings [Video 12, 90:57–92:44].

---

# Chapter 13: Introduction to the Attention Mechanism


> *[Editorial: Continuing from "The Entire Data Preprocessing Pipeline of Large Language Models (LLMs)"]*

In this chapter, we explore the attention mechanism. Building on the previous chapters covering data preparation and LLM architecture, we will cover: the motivation behind the attention mechanism, its role in handling long-term dependencies, and an overview of different types of attention.

The attention mechanism is described as the engine that drives the power of large language models (LLMs) [v13_c001, v13_c002]. It is a crucial component within the LLM pipeline, following data preparation and preceding the LLM architecture itself [Video 13, 00:00–01:49]. This mechanism is considered the secret sauce behind Transformers, which are fundamental to modern LLMs like ChatGPT [Video 13, 00:00–01:49].

The need for attention arises from the challenges LLMs face with complex sentences that contain long-term dependencies [Video 13, 02:58–04:43]. For instance, in the sentence "The cat that was sitting on the mat which was next to the dog jumped," a human can easily identify that the "cat" is the subject and "jumped" is the action [Video 13, 02:58–04:43]. However, without an attention mechanism, an LLM might struggle to associate "cat" with "jumped," potentially misattributing the action to the "dog" or focusing solely on the cat being on the mat [Video 13, 04:24–06:11]. The attention mechanism allows the LLM to understand which words are most relevant to a particular subject or action, even across long distances in the text [v13_c003, v13_c004].

Historically, sequence models like Recurrent Neural Networks (RNNs) have struggled with capturing these long-term dependencies [Video 13, 05:52–07:41]. In an RNN encoder-decoder architecture, the encoder processes the input sequence and maintains a hidden state that captures memory [Video 13, 16:09–17:57]. However, the decoder typically has no access to previous hidden states, leading to a loss of context, especially in long and complex sentences [v13_c015, v13_c017]. The final hidden state of the RNN encoder becomes a bottleneck, making it difficult to retain all necessary information [v13_c017, v13_c019]. This limitation means that RNNs struggle to capture longer dependencies, such as the relationship between "cat" and "jumped" in the example sentence [v13_c018, v13_c019].

The core idea behind the attention mechanism, particularly in the context of encoder-decoder models, is to allow the decoder to selectively access different parts of the input sequence at each decoding step [Video 13, 29:20–31:09]. This selective access provides a form of "dynamic focus," enabling the model to decide which inputs to focus on and how much attention to give to each one during every decoding step [Video 13, 36:40–38:26]. This contrasts with the word-by-word translation approach, which often fails because word order and meaning can shift significantly between languages [v13_c008, v13_c009]. The context vector in such architectures aims to capture the overall meaning and memory of the input sentence [Video 13, 14:40–16:29].

To build a comprehensive understanding of attention, a sequential approach is recommended, starting with simpler forms before moving to more complex ones [Video 13, 05:52–07:41]. The series of lectures on attention will cover simplified self-attention, followed by self-attention which introduces trainable weights, and then causal attention, which is particularly relevant for generative tasks like predicting the next word [v13_c005, v13_c006]. The ultimate goal is to understand multi-head attention, which is the mechanism used in modern LLMs like GPT [Video 13, 05:52–07:41].

---

# Chapter 14: Simplified Attention Mechanism


> *[Editorial: Continuing from "Introduction to the Attention Mechanism"]*

In this chapter, we explore the mathematical foundations and a simplified implementation of the attention mechanism. Building on the previous lecture's intuition behind attention and the limitations of recurrent neural networks, we will cover: a simplified self-attention mechanism without trainable weights, the calculation of attention scores, and the derivation of context vectors.

We begin by outlining the plan for understanding the attention mechanism, starting with a simplified version without trainable weights to grasp the core idea [Video 14, 00:00–01:48]. In subsequent lectures, we will progress to self-attention with trainable weights as used in modern LLMs like GPT, followed by causal attention and multi-head attention [Video 14, 01:28–03:16].

For today's lecture, the primary goal is to implement a simple variant of the self-attention mechanism that is free from any trainable weights [Video 14, 01:28–03:16]. To motivate this, we will use the sentence "your journey starts with one step" [Video 14, 01:28–03:16].

When a sentence is given to a large language model, several preprocessing steps occur [Video 14, 01:28–03:16]. First, the sentence is converted into individual tokens using a tokenizer, such as GPT's byte-pair encoder, resulting in token IDs for each token [Video 14, 01:28–03:16]. These token IDs are then transformed into vector representations, also known as vector embeddings [Video 14, 01:28–03:16]. Each word in the input sentence will have a vector embedding in a higher-dimensional space, which can be 500, 700, or even over a thousand dimensions in LLMs like GPT [Video 14, 02:56–04:44]. For simplicity in this demonstration, we will consider a three-dimensional vector space [Video 14, 02:56–04:44].

These vector embeddings capture the semantic meaning of each word, meaning semantically related words like "cat" and "puppy" will have closer vector representations [Video 14, 02:56–04:44]. However, a limitation of these embedding vectors is that they do not inherently contain information about how a specific word relates to other words in the sentence, nor their relative importance [Video 14, 02:56–04:44]. This contextual information is crucial for tasks like predicting the next word in a sequence [Video 14, 02:56–04:44].

The attention mechanism addresses this limitation by transforming the vector embedding of a word into a context vector [Video 14, 04:24–06:11]. The context vector is an enriched embedding that includes not only the semantic meaning but also information about the word's relationships with other words in the sentence [Video 14, 04:24–06:11]. This contextual information significantly aids in predicting the next word in LLM tasks [Video 14, 04:24–06:11]. A context vector is generated for each of the initial embedding vectors [Video 14, 04:24–06:11].

The fundamental goal of all attention mechanisms, from the simplified version to complex multi-head attention in modern LLMs, is to convert embedding vectors into context vectors, which then serve as inputs to the LLM [Video 14, 05:53–07:40].

Let's consider the input sentence "your journey starts with one step" [Video 14, 01:28–03:16]. Each token is converted into a three-dimensional vector embedding, denoted as X1, X2, X3, and so on, for each token [Video 14, 05:53–07:40]. For simplicity in this lecture, the terms "token" and "word" will be used interchangeably, although in practice, one token does not always equal one word due to subword tokenization [Video 14, 05:53–07:40].

The first step in implementing the attention mechanism is to compute intermediate values, referred to as attention scores [Video 14, 13:12–15:01]. These scores quantify the importance of each word in the input for a given query word [Video 14, 14:41–16:29]. For instance, when considering the query word "journey," we need to determine how much attention to pay to other words like "your," "starts," "with," "one," and "step" [Video 14, 14:41–16:29].

To calculate these attention scores, we can utilize the dot product between vectors [Video 14, 19:04–20:53]. The dot product of two vectors is maximized when they are aligned (angle is zero, cosine is one) and minimized (zero) when they are perpendicular (angle is 90 degrees, cosine is zero) [Video 14, 19:04–20:53]. Therefore, a higher dot product indicates greater alignment or similarity between vectors [Video 14, 19:04–20:53].

In the context of attention, we often use query, key, and value vectors derived from the input embeddings [Video 14, 08:50–10:36]. The query vector represents the token for which we are calculating the context vector [Video 14, 11:45–13:31]. The key vectors are used to calculate the attention scores by comparing them with the query vector [Video 14, 16:08–17:55]. The value vectors contain the actual information that will be aggregated based on the attention weights [Video 14, 17:39–19:23].

To compute the attention scores (W), we take the dot product of the query vector (Q) with each key vector (K) [Video 14, 20:33–22:20]. This results in a set of scores, where each score indicates the relevance of a particular key (and its associated word) to the query [Video 14, 20:33–22:20].

These raw attention scores are then normalized using the softmax function to obtain attention weights [Video 14, 29:21–31:08]. The softmax function ensures that the attention weights are positive and sum up to one, representing a probability distribution over the input tokens [Video 14, 29:21–31:08]. These normalized attention weights signify how much attention should be paid to each input token when constructing the context vector for the query token [Video 14, 29:21–31:08].

Finally, the context vector (Z) is computed as a weighted sum of the value vectors (V), where the weights are the calculated attention weights [Video 14, 30:50–32:36]. This process effectively aggregates information from the input sequence, prioritizing tokens that are more relevant to the query, as determined by the attention weights [Video 14, 30:50–32:36]. The resulting context vector provides a richer, context-aware representation of the query token [Video 14, 04:24–06:11].

---

# Chapter 15: Coding the Self-Attention Mechanism with Key, Query, and Value Matrices


> *[Editorial: Continuing from "Simplified Attention Mechanism"]*

In this chapter, we explore the implementation of the self-attention mechanism with trainable weights. Building on the foundational understanding of self-attention from the previous lecture, we will cover: the role of query, key, and value matrices, the calculation of attention scores and weights using these matrices, the computation of context vectors, and the implementation of a self-attention class in PyTorch.

In the previous lecture, we implemented a simplified self-attention mechanism without trainable weights [v15_c001, v15_c004]. We observed how to convert the vector embedding for each token into a context vector for that token [Video 15, 00:00–01:49]. This process involved breaking down a sentence into embedding vectors, identifying a query, and then calculating attention scores between the query and all input embedding vectors [Video 15, 01:28–03:15]. These attention scores quantified the importance of each word relative to the query [Video 15, 01:28–03:15]. Subsequently, these scores were normalized to obtain attention weights, which sum up to one [Video 15, 01:28–03:15]. Finally, context vectors were computed as a weighted sum of the attention weights and the input vectors [Video 15, 02:57–04:43]. The context vector for a given query was found by multiplying each value vector by its corresponding attention weight and summing these products [v15_c003, v15_c036].

Today, we will delve into a more realistic implementation that includes trainable weights [Video 15, 04:26–06:13]. The self-attention mechanism, also known as scaled dot product attention, is central to architectures like GPT and other popular LLMs [Video 15, 04:26–06:13]. At the heart of this trainable mechanism are three key components: query, key, and value [Video 15, 07:21–09:09]. These components are derived from the input embeddings through projection matrices, which map inputs into different dimensional spaces [Video 15, 10:19–12:04].

The query represents the current token the model is focusing on, analogous to a search query in a database [Video 15, 74:49–76:35]. Each item in the input sequence has a key, which is used to match with the query [Video 15, 74:49–76:35]. The value, on the other hand, represents the actual content or representation of the input items themselves [Video 15, 76:16–78:05].

The process begins with calculating attention scores by finding the dot product between the query and the key [Video 15, 24:56–26:45]. Before applying the softmax function, these scores are scaled by the square root of the key's dimension [Video 15, 36:41–38:27]. This scaling helps to mitigate the variance in the dot product, which can increase due to the multiplication of two random numbers [Video 15, 45:30–47:17]. The softmax function then normalizes these scaled scores into attention weights, ensuring they sum to one and remain between zero and one [Video 15, 36:41–38:27]. These attention weights sum up to one [Video 15, 01:28–03:15].

Finally, the context vector is calculated as a weighted sum of the value vectors, using the computed attention weights [v15_c003, v15_c036]. Specifically, for each input embedding, its value vector is multiplied by the corresponding attention weight, and all these resulting vectors are summed to produce the final context vector [Video 15, 51:22–53:08]. The context vector can be thought of as an enriched input embedding vector [Video 15, 05:53–07:39].

We will implement a self-attention Python class that includes a forward method to compute keys, queries, values, attention scores, attention weights, and context vectors efficiently [Video 15, 60:09–61:56]. This class will utilize `nn.Module`, a fundamental building block in PyTorch for creating and managing model layers [Video 15, 64:33–66:21], and `nn.Linear` layers, which perform matrix multiplication, especially when bias units are disabled [Video 15, 68:59–70:44]. We will also explore causal attention, which prevents the model from accessing future information in the sequence [Video 15, 76:16–78:05], and multi-head attention, which involves splitting the attention mechanism into multiple heads [Video 15, 76:16–78:05].

---

# Chapter 16: Causal Self-Attention Mechanism


> *[Editorial: Continuing from "Coding the Self-Attention Mechanism with Key, Query, and Value Matrices"]*

In this chapter, we explore the causal self-attention mechanism. Building on the self-attention mechanism with trainable weights, we will cover:

*   The concept of causal attention and its relation to masked attention.
*   The process of calculating attention scores, weights, and context vectors.
*   Implementing causal attention and handling potential data leakage.
*   Efficient implementation strategies and handling batches.

The first step in any data processing pipeline for a large language model is tokenization, converting words into tokens, then token IDs, and finally into vector embeddings [Video 16, 01:29–03:17]. These initial vector embeddings are known as input embeddings, which encode semantic meaning about a token [Video 16, 02:57–04:46]. The goal of the attention mechanism is to transform these input embeddings into context embeddings or context vectors for each token [Video 16, 02:57–04:46]. Unlike input embeddings, context vectors encode not only the semantic meaning of a token but also how it relates to all other words in the sequence [Video 16, 02:57–04:46]. This richer representation is crucial for improving the accuracy of next-word predictions [Video 16, 02:57–04:46].

To achieve this, we first obtain query, key, and value matrices by multiplying the input embeddings with trainable weight matrices (WQ, WK, WV) [Video 16, 04:24–06:13]. The next step involves computing attention scores by multiplying the queries matrix with the transpose of the keys matrix [v16_c004, v16_c005]. These attention scores are then converted into attention weights by dividing by the square root of the key dimension and applying the softmax function [v16_c005, v16_c006]. Finally, the context vector is calculated by multiplying the attention weight matrix by the values matrix [Video 16, 07:20–09:06].

Causal attention, also known as masked attention, restricts the model to only consider previous and current inputs in a sequence when processing any given token [Video 16, 08:49–10:36]. This is essential for generative models where the prediction of a token should not depend on future tokens [Video 16, 10:16–12:04]. In the context of self-attention, this means masking out attention weights above the diagonal in the attention score matrix [v16_c009, v16_c010]. This masking ensures that a token at a specific position can only attend to tokens at positions less than or equal to its own position [Video 16, 14:42–16:29].

A naive implementation might involve calculating all attention scores first and then applying a mask. However, this can lead to data leakage because even if the scores above the diagonal are masked, the softmax denominator still includes these scores, allowing future tokens to indirectly influence previous token's attention scores [Video 16, 24:56–26:43]. To prevent this, an efficient causal attention implementation involves replacing elements above the diagonal with negative infinity before applying the softmax function [Video 16, 26:25–28:12]. This ensures that the softmax output for these positions becomes effectively zero [Video 16, 26:25–28:12].

An upper triangular matrix has all elements below the diagonal as zero, while a lower triangular matrix has all elements above the diagonal as zero [Video 16, 19:05–20:52]. In causal attention, we are interested in a lower triangular matrix of attention weights, where elements above the diagonal are zeroed out [Video 16, 19:05–20:52]. This is achieved by setting these elements to negative infinity before the softmax [Video 16, 26:25–28:12].

Dropout is a deep learning technique where neurons in different layers are randomly switched to zero during training [Video 16, 32:18–34:04]. In the context of the attention mechanism, dropout randomly zeros out some elements with probability P, and the outputs are scaled by a factor of 1 / (1 - P) [Video 16, 38:09–39:57]. This helps prevent overfitting [Video 16, 38:09–39:57].

When implementing causal attention, the class should be designed to handle multiple sentences or batches at once [v16_c029, v16_c030]. This involves correctly applying the causal mask across the batch dimension [Video 16, 44:01–45:48]. For matrices that are fixed and do not need to be trained, such as the causal mask itself, the `register_buffer` method is used [Video 16, 51:22–53:08]. Buffers are automatically moved to the appropriate device (CPU or GPU) along with the model, which is relevant for future training steps [Video 16, 51:22–53:08].

---

# Chapter 17: Multi-Head Attention Part 1: Basics and Python Code


> *[Editorial: Continuing from "Causal Self-Attention Mechanism"]*

In this chapter, we explore the Multi-Head Attention mechanism. Building on the concepts of self-attention and causal attention from previous lectures, we will cover:

*   The fundamental idea behind multi-head attention.
*   The first approach to implementing multi-head attention by concatenating context vectors.
*   A review of the causal attention mechanism as a foundation.
*   The process of computing attention scores and weights.
*   Modifications for causal attention.
*   The calculation of context vectors.
*   Implementation details including batch processing.
*   The strategy for implementing multi-head attention by stacking attention heads.
*   The concatenation of context vectors from multiple heads.
*   The implementation of a multi-head attention wrapper class.

Multi-head attention is a crucial component in modern LLMs [Video 17, 00:00–01:48]. The term "multi-head" refers to dividing the attention mechanism into multiple independent heads [Video 17, 13:12–14:59]. There are two main approaches to multi-head attention: one involves concatenating context vector matrices from different query, key, and value matrices, while the second is a more unified approach commonly used in modern LLMs [Video 17, 00:00–01:48]. This lecture will focus on the first type, which utilizes concatenation [Video 17, 00:00–01:48].

Before diving into multi-head attention, it's beneficial to review the causal attention mechanism, as multi-head attention is an extension of it [Video 17, 01:30–03:18]. In causal attention, we start with input embedding vectors for each token, such as "your journey starts with one step" [Video 17, 01:30–03:18]. The goal of any attention mechanism, including causal and multi-head attention, is to convert these input embedding vectors into context vectors [Video 17, 01:30–03:18]. Context vectors are a more enriched form of input embedding vectors because they encode information about how a word relates to other words in the sequence, unlike input embeddings which only capture semantic meaning [v17_c002, v17_c003]. For instance, the input embedding for "journey" captures its meaning but not how much attention it should pay to words like "step" or "one" [Video 17, 01:30–03:18]. The context vector encodes this relational information, making it a richer representation [Video 17, 02:57–04:44].

The first step in the causal attention mechanism involves multiplying the input embeddings with three trainable weight matrices: one for queries, one for keys, and one for values [Video 17, 02:57–04:44]. These weight matrices have dimensions that determine the output dimension, which is multiplied by the number of tokens to produce the query, key, and value matrices [Video 17, 02:57–04:44]. Initially, the parameters of these weight matrices are random and are trained and optimized through backpropagation [Video 17, 02:57–04:44].

Following the generation of queries, keys, and values, the next step is to compute the attention scores [Video 17, 04:26–06:12]. Attention scores are calculated by multiplying the queries matrix with the transpose of the keys matrix [Video 17, 04:26–06:12]. Each row in the attention score matrix corresponds to a token, and each element in that row indicates how much importance that particular token (key) should receive when considering the current token (query) [Video 17, 04:26–06:12]. For example, the second row, corresponding to "journey," shows the attention scores between "journey" and all other tokens in the sequence [Video 17, 04:26–06:12].

In the causal attention mechanism, a modification is applied to these attention scores: all scores above the diagonal are set to zero [Video 17, 05:52–07:40]. This ensures that a token can only attend to tokens that appear before it in the sequence, preventing information leakage from future tokens [Video 17, 05:52–07:40]. After this modification, the resulting attention scores are used to compute the attention weights [Video 17, 05:52–07:40].

Finally, the context vector matrix is calculated by multiplying the attention weights with the values matrix [Video 17, 07:20–09:07]. The causal attention mechanism also supports batch processing, allowing for the processing of multiple sequences simultaneously [Video 17, 08:49–10:36]. The causal attention class developed previously can handle these batches, even if they contain different numbers of tokens [Video 17, 08:49–10:36].

To implement multi-head attention, we will create multiple instances of the causal self-attention mechanism, each with its own set of trainable weight matrices for queries, keys, and values [v17_c010, v17_c011]. This means instead of one set of weight matrices, we will have multiple sets, one for each attention head [Video 17, 14:41–16:27]. Each head will independently compute its own context vector matrix [Video 17, 13:12–14:59]. The outputs from these individual attention heads, which are the context vector matrices, are then concatenated together to form the ultimate context vector matrix for the multi-head attention layer [Video 17, 16:09–17:56]. This process is managed by a multi-head attention wrapper class that stacks these multiple instances of the attention mechanism [Video 17, 13:12–14:59].

---

# Chapter 18: Multi-Head Attention Part 2: Efficient Implementation


> *[Editorial: Continuing from "Multi-Head Attention Part 1: Basics and Python Code"]*

In this chapter, we explore an efficient implementation of Multi-Head Attention. Building on the foundational understanding of the self-attention mechanism, we will cover: the concept of multi-head attention with weight splits, input representation, output dimension and head configuration, weight matrix initialization, query, key, and value calculation, unrolling dimensions for heads, grouping by heads, attention score calculation, attention score matrix interpretation, and causal attention masking.

In the previous implementation of multi-head attention, multiple weight matrices were created for each attention head, leading to numerous matrix multiplications [Video 18, 00:00–01:49]. For instance, if a model used 96 attention heads, it would require 96 multiplications to obtain the queries matrix, another 96 for the keys matrix, and 96 for the values matrix, which is inefficient [v18_c001, v18_c002]. The new approach, termed multi-head attention with weight splits, significantly reduces these initial matrix multiplications [v18_c002, v18_c003].

The input to the attention mechanism has three dimensions: batch size, the number of tokens, and the input dimension (D_in), where D_in represents the dimension of the vector embedding for each token [v18_c007, v18_c008]. Two crucial decisions are made when configuring multi-head attention: the output dimension (D_out) for each token's context vector, and the number of attention heads [v18_c008, v18_c009]. The dimension of each attention head, known as head_dim, is calculated by dividing the output dimension (D_out) by the total number of heads [v18_c009, v18_c010].

Trainable weight matrices (W_k, W_q, W_v) are initialized with dimensions D_in multiplied by D_out [v18_c010, v18_c011]. The input is then multiplied with these initialized weight matrices to obtain the keys, queries, and values matrices, each having dimensions of batch size, number of tokens, and D_out [Video 18, 16:08–17:55].

To accommodate multiple heads, the last dimension (D_out) of the keys, queries, and values is unrolled. This process expands the tensors from a 3D shape (batch, tokens, D_out) to a 4D shape (batch, tokens, num_heads, head_dim) [v18_c013, v18_c014, v18_c015, v18_c016]. Subsequently, the dimensions are transposed to group the data by the number of heads rather than by the number of tokens, changing the tensor shape from (batch, num_heads, tokens, head_dim) to (batch, tokens, num_heads, head_dim) [v18_c017, v18_c018, v18_c019, v18_c020]. This grouping is essential for the parallel computation of attention scores for each head.

Attention scores are computed by multiplying the queries matrix with the transpose of the keys matrix, ensuring that each head's queries are multiplied with the corresponding head's keys transpose [v18_c020, v18_c021, v18_c022]. The resulting attention score matrix has dimensions (batch, num_heads, num_tokens, num_tokens) [v18_c022, v18_c023, v18_c024]. Each block within this matrix, corresponding to a specific head, illustrates the attention scores between each token (row) and all other tokens (column) [v18_c023, v18_c024].

For implementing causal attention, elements above the main diagonal in the attention scores matrix are set to negative infinity [v18_c025, v18_c026, v18_c029]. This masking ensures that a token can only attend to itself and preceding tokens in the sequence [v18_c025, v18_c026, v18_c029]. After applying the softmax function, the attention weights matrix retains the same dimensions as the attention scores: (batch size, number of heads, number of tokens, number of tokens) [Video 18, 39:38–41:24]. The ultimate aim of all attention mechanisms is to compute the context Vector matrix [Video 18, 44:03–45:48].

This efficient procedure, implementing multi-head attention with weight splits, is considerably more efficient than previous methods [Video 18, 01:28–03:16]. Instead of maintaining separate classes for multi-head attention wrappers and causal attention modules, both functionalities are integrated into a single multi-head attention class [Video 18, 05:53–07:40]. This consolidation, along with the weight splitting technique, streamlines the computation and reduces the number of initial matrix multiplications [v18_c003, v18_c005]. The larger initial weight matrices inherently include the head dimension, and the resulting queries, keys, and values are then split based on the number of heads [v18_c003, v18_c004]. The output dimension, D_out, is the dimension of the context vector for each token, and its value must be decided upon [Video 18, 11:45–13:36].

---

# Chapter 19: Birds Eye View of the LLM Architecture


> *[Editorial: Continuing from "Multi-Head Attention Part 2: Efficient Implementation"]*

In this chapter, we explore the high-level architecture of Large Language Models (LLMs). Building on the foundational concepts of attention mechanisms and embeddings from previous chapters, we will cover:

*   The stages of LLM development.
*   The components of a Transformer block.
*   The workflow from tokenization to output generation.
*   A conceptual overview of a GPT model.

We are currently in Stage 1 of building an LLM from scratch, which involves laying the foundations [Video 19, 00:00–01:48]. This stage includes data preparation, sampling, tokenization, vector embeddings, positional embeddings, and the attention mechanism [Video 19, 00:00–01:48]. The attention mechanism is crucial as it serves as the fundamental building block for understanding LLMs and is at the heart of Transformers [v19_c001, v19_c002, v19_c006, v19_c007].

To understand how all the learned components like input embeddings and positional embeddings come together, we need to delve into the LLM architecture [Video 19, 01:28–03:16]. Large language models are essentially deep neural networks, and the Transformer architecture is central to their design [Video 19, 01:28–03:16]. The process begins with tokenizing input text, followed by generating token IDs [Video 19, 02:57–04:46]. These token IDs are then converted into vector embeddings [Video 19, 02:57–04:46].

The final embedding vectors for each token are transformed into context vectors through masked multi-head attention [Video 19, 04:25–06:12]. The primary goal of attention, specifically multi-head attention, is to convert input embedding vectors into context vectors [Video 19, 04:25–06:12]. Context vectors provide a richer representation than simple embedding vectors because they capture not only the semantic meaning of a token but also its relationship to all other tokens in the sentence [Video 19, 04:25–06:12].

The masked multi-head attention is a key part of the Transformer block [Video 19, 04:25–06:12]. The Transformer block is the most critical component of the LLM architecture, integrating various linked aspects [Video 19, 04:25–06:12]. Within a Transformer block, after the initial embedding vectors are processed, a layer normalization is applied [Video 19, 05:52–07:40]. Following this is the masked multi-head attention, which converts input embedding tokens into context vectors [Video 19, 05:52–07:40]. These context vectors then pass through a dropout layer [Video 19, 05:52–07:40]. Shortcut connections, indicated by plus signs and arrows, are present, feeding the output to another layer normalization [Video 19, 05:52–07:40]. Subsequently, a feed-forward neural network is utilized, followed by another dropout layer and an additional shortcut connection [Video 19, 05:52–07:40]. Further examination of the feed-forward neural network reveals the presence of a JLo activation function [Video 19, 05:52–07:40].

To visualize how these components fit together, a dummy GPT model architecture can be created [v19_c014, v19_c015, v19_c016]. The forward method of this GPT model is designed to take an input and produce the next word as output [v19_c015, v19_c016, v19_c017]. The workflow involves tokenizing the input, generating token IDs, and converting these IDs into vector embeddings [Video 19, 23:30–25:16]. These embeddings are then processed by the Transformer block, and the output is decoded to predict the next word [Video 19, 23:30–25:16].

For instance, the GPT-2 small model features 124 million parameters and 12 Transformer blocks, with a D-model (vector embedding size) of 768 [v19_c008, v19_c009, v19_c013]. The token embedding matrix has rows equal to the model's vocabulary size, where each row corresponds to a token ID, and the length of each row is 768 [Video 19, 24:57–26:44]. This token embedding matrix is also referred to as the lookup matrix, as it directly provides vector embeddings when token IDs are input [Video 19, 26:25–28:12]. The number of rows in this matrix equals the vocabulary size, and the number of columns equals the embedding dimension, meaning each token ID is associated with a 768-dimensional vector [Video 19, 29:20–31:08].

The context length defines the maximum number of words used to predict the next word [Video 19, 14:41–16:27]. The embedding dimension refers to each token in the vocabulary being projected into a vector space [Video 19, 14:41–16:27]. The vocabulary size indicates the total number of subwords present, as exemplified by GPT-2's use of a byte-pair encoder, which is a subword tokenizer [Video 19, 13:12–14:59]. The "out of vocabulary" problem arises when input text contains tokens not present in the model's vocabulary [Video 19, 14:41–16:27].

Key hyperparameters include the number of layers, which corresponds to the number of Transformer blocks, and the number of heads, referring to the number of attention heads [Video 19, 16:09–17:57]. Other parameters include the drop rate, which is the dropout rate, and the query key value bias (Q KV bias), which is the bias term used during the initialization of the query, key, and value matrices [Video 19, 17:38–19:23]. The final output of the model is referred to as logits [Video 19, 36:40–38:28].

---

# Chapter 20: Layer Normalization in the LLM Architecture


> *[Editorial: Continuing from "Birds Eye View of the LLM Architecture"]*

In this chapter, we explore Layer Normalization in the LLM architecture. Building on the Transformer block, we will cover:

*   The role and placement of Layer Normalization within the GPT architecture.
*   The reasons for using Layer Normalization, including stability and efficiency.
*   The mechanism of Layer Normalization.
*   The mathematical formulation and implementation details of Layer Normalization.
*   Comparison with Batch Normalization.

The Transformer block, a key component of the GPT architecture, is composed of several elements including layer normalization, activation functions, feedforward neural networks, and shortcut connections [Video 20, 00:00–01:48]. Within the GPT architecture, input text is first tokenized and then processed through token embeddings and positional embedding vectors [Video 20, 01:28–03:17]. These embeddings are then fed into the Transformer block, which contains multiple layers [Video 20, 01:28–03:17]. After passing through the Transformer block, output layers decode the result to predict the next word [Video 20, 01:28–03:17].

Layer normalization is strategically placed at multiple points within the Transformer block, appearing both before and after the multi-head attention layer [v20_c002, v20_c003]. Furthermore, layer normalization is also applied outside the Transformer block, specifically before the final output layer [v20_c002, v20_c003]. Due to its presence in various locations, it is beneficial to define a separate class for layer normalization when coding the GPT architecture [Video 20, 02:56–04:43].

The primary reasons for incorporating layer normalization into deep neural networks are to enhance the stability and efficiency of the training process [Video 20, 04:25–06:11]. Training deep neural networks can be challenging due to the potential for vanishing or exploding gradients, which can lead to unstable training dynamics [Video 20, 04:25–06:11]. Layer normalization helps to mitigate these issues [Video 20, 04:25–06:11].

Layer normalization works by adjusting the outputs of a specific layer to have a mean of zero and a variance of one [v20_c008, v20_c009, v20_c010, v20_c011, v20_c014, v20_c015, v20_c017, v20_c020]. This is achieved by subtracting the mean and dividing by the standard deviation (the square root of the variance) for each output [v20_c008, v20_c009, v20_c010, v20_c011, v20_c014, v20_c015, v20_c017, v20_c020]. The layer normalization technique normalizes along the feature dimension (columns) and is independent of the batch size [v20_c026, v20_c027]. This independence from batch size offers greater flexibility and stability, particularly in distributed training scenarios [v20_c026, v20_c027].

One significant problem addressed by layer normalization is internal covariate shift [Video 20, 08:50–10:35]. This occurs because as training progresses, the inputs to each layer can change, which complicates weight updates and slows down convergence [Video 20, 08:50–10:35]. By normalizing the mean and standard deviation of layer outputs, layer normalization reduces this internal covariate shift, thereby accelerating convergence [Video 20, 08:50–10:35]. The outputs of layers directly influence gradient values, and by controlling the magnitude of these outputs through normalization, layer normalization helps keep gradient magnitudes from becoming excessively large or small, ensuring stable training [Video 20, 07:21–09:09]. If gradients become too large, they can 'explode' by the time they reach earlier layers, leading to an exploded gradient problem [Video 20, 07:21–09:09].

Mathematically, layer normalization involves calculating the mean and variance of the inputs to a layer [v20_c010, v20_c011, v20_c014, v20_c015, v20_c017, v20_c020]. For each output, the mean is subtracted, and the result is divided by the square root of the variance [v20_c010, v20_c011, v20_c014, v20_c015, v20_c017, v20_c020]. To prevent division by zero, a small constant, epsilon, is added to the variance before taking the square root [v20_c020, v20_c021].

Following the normalization step, the output is then subjected to a scale and shift operation using two trainable parameters [v20_c019, v20_c020, v20_c021]. These parameters, which have the same dimension as the input, are automatically adjusted by the LLM during training if doing so improves performance on the training task [Video 20, 29:21–31:07]. This scale and shift mechanism allows the model to learn the most appropriate scaling and shifting for the data it is processing [Video 20, 29:21–31:07].

In contrast to batch normalization, which normalizes across an entire batch and is dependent on batch size, layer normalization normalizes within a single data point's features and is independent of batch size [v20_c026, v20_c027]. This makes layer normalization more suitable for scenarios with small batch sizes or when independence from batch size is crucial [v20_c026, v20_c027]. Bessel's correction, a method used in variance calculation where n-1 is used instead of n, is also relevant in variance computation [v20_c022, v20_c023].

---

# Chapter 21: The GELU Activation Function and Feedforward Networks


> *[Editorial: Continuing from "Layer Normalization in the LLM Architecture"]*

In this chapter, we explore the GELU activation function and the feedforward neural network within the Transformer block. Building on our understanding of the Transformer block architecture, we will cover:
* The GELU activation function and its mathematical definition.
* The limitations of the ReLU activation function.
* The feedforward neural network architecture and its operation.
* The advantages of the GELU activation function.

The Transformer block is a fundamental component of the GPT architecture [Video 21, 00:00–01:48]. To understand the Transformer block, we must examine its constituent layers individually [Video 21, 01:29–03:16]. The Transformer block is composed of several stacked layers, beginning with layer normalization, followed by multi-head attention, and a dropout layer [Video 21, 01:29–03:16]. A shortcut connection is indicated by a plus sign, preceding another layer normalization layer [Video 21, 01:29–03:16]. Finally, the output of the second layer normalization is fed into a feedforward neural network, which is the focus of this lecture [Video 21, 01:29–03:16].

Upon closer inspection, the feedforward neural network within the Transformer block comprises linear layers and a GELU (Gaussian Error Linear Unit) activation function [Video 21, 01:29–03:16]. While linear layers are standard in neural networks, the GELU activation function might be unfamiliar, as common alternatives like ReLU and sigmoid are more frequently encountered [Video 21, 01:29–03:16]. The objective of this lecture is to implement this feedforward neural network submodule [Video 21, 02:56–04:44].

Before delving into GELU, it's beneficial to understand the ReLU activation function [Video 21, 02:56–04:44]. For positive input values (X > 0), ReLU returns the input value itself, while for negative values (X < 0), it returns zero [Video 21, 04:24–06:12]. This results in a function that is flat for negative inputs and linear for positive inputs [Video 21, 04:24–06:12]. A drawback of ReLU is its non-differentiability at X=0 and the fact that it can lead to the "dead neuron problem" [Video 21, 04:24–06:12]. The dead neuron problem occurs when a neuron's output becomes negative, causing the ReLU activation to output zero, and subsequently, that neuron ceases to contribute to the learning process [Video 21, 04:24–06:12].

Understanding ReLU's limitations motivates the exploration of the GELU activation function [Video 21, 05:54–07:41]. Mathematically, the GELU activation function is defined as the product of the input variable X and the cumulative distribution function (CDF) of the standard Gaussian distribution, denoted as Φ(X) [Video 21, 05:54–07:41]. Thus, GELU(X) = X * Φ(X) [Video 21, 05:54–07:41]. The CDF of a standard Gaussian distribution, Φ(X), approaches 1 for large positive values of X, meaning that for very high positive inputs, GELU(X) approximates X * 1, which is X [Video 21, 05:54–07:41].

Instead of using the exact cumulative distribution function, an approximation is often employed for GELU, particularly in training models like GPT-2 [Video 21, 07:20–09:08]. This approximation, denoted as GELU(X), is given by 0.5 * X * (1 + tanh(sqrt(2/π) * (X + 0.044 * X^3))) [Video 21, 07:20–09:08]. The implementation of this approximation involves a forward pass calculation [Video 21, 10:17–12:03].

The GELU activation function offers several advantages over ReLU [Video 21, 08:48–10:36]. It is smooth and differentiable across all values of X [Video 21, 08:48–10:36]. Crucially, it does not output zero for negative inputs, thereby avoiding the dead neuron problem [Video 21, 08:48–10:36]. Experimental results with LLMs suggest that GELU generally performs better than ReLU [Video 21, 08:48–10:36].

The feedforward neural network within the Transformer block is a small neural network submodule [Video 21, 02:56–04:44]. It consists of two linear layers sandwiching a GELU activation function [Video 21, 13:14–15:00]. The input dimension typically matches the embedding dimension (e.g., 768 for GPT-2) [Video 21, 14:41–16:27]. The first linear layer expands the input dimension to a larger space, usually four times the original embedding dimension (e.g., 3072) [Video 21, 14:41–16:27]. This expansion is followed by the GELU activation function [Video 21, 13:14–15:00]. The second linear layer then contracts the output dimension back to the original embedding size [Video 21, 14:41–16:27]. This structure can be conceptualized as an expansion-contraction neural network [Video 21, 16:09–17:57].

The operation of this feedforward neural network involves modifying each dimension of a token's representation independently, without considering other tokens [Video 21, 17:37–19:24]. It performs an expansion, applies the GELU activation, and then a contraction [Video 21, 22:00–23:48]. This expansion-contraction design is powerful because it maintains the input's dimensionality while allowing for a richer exploration of the feature space [Video 21, 16:09–17:57]. The sequential construction of these layers, including the linear transformations and the GELU activation, is a common implementation pattern [v21_c014, v21_c015, v21_c016].

A key aspect of the Transformer block's design is the uniformity of dimensions throughout its layers [Video 21, 24:57–26:45]. At each stage—layer normalization, multi-head attention, dropout, and the feedforward neural network—the dimensionality of the data is preserved [Video 21, 24:57–26:45]. This consistency simplifies the overall architecture, facilitates the stacking of multiple layers, and enhances the model's scalability [Video 21, 24:57–26:45].

---

# Chapter 22: Shortcut Connections in LLM Architecture


> *[Editorial: Continuing from "The GELU Activation Function and Feedforward Networks"]*

In this chapter, we explore shortcut connections within LLM architectures. Building on the Transformer block, we will cover:

* The purpose and mechanics of shortcut connections.
* How they address the vanishing gradient problem.
* Their implementation and impact on training.

Shortcut connections are a crucial component of the Transformer block, which is the core of the GPT architecture [Video 22, 00:00–01:48]. These connections significantly simplify the training process for large language models [Video 22, 00:00–01:48]. You may encounter these connections referred to as skip connections or residual connections in machine learning and deep learning literature; they all refer to the same concept [Video 22, 01:28–03:15].

Initially, shortcut connections were developed in computer vision to combat the vanishing gradients problem [Video 22, 01:28–03:15]. The vanishing gradient problem occurs when gradients progressively diminish as they propagate backward through a neural network [Video 22, 02:58–04:46]. When these gradients become extremely small, weight updates are minimal or cease altogether, leading to stagnant learning and delayed convergence, hindering the LLM's ability to learn effectively [v22_c003, v22_c004]. If gradients approach zero, the weight update rule, which involves subtracting the gradient (multiplied by a step size), results in the new weight being nearly identical to the old weight, effectively halting learning [Video 22, 04:25–06:13].

Shortcut connections provide an alternative pathway for gradients to flow, bypassing one or more layers [Video 22, 05:53–07:39]. This is achieved by adding the output of an earlier layer to the output of a later layer [v22_c005, v22_c006]. This addition introduces a '+1' term into the gradient calculation during the backward pass, ensuring that the gradient does not vanish [v22_c009, v22_c010].

The inclusion of shortcut connections helps stabilize training by ensuring a more consistent flow of gradients through the network's layers [v22_c010, v22_c021]. Furthermore, using skip connections contributes to a smoother loss landscape, reducing the likelihood of getting stuck in local minima and making optimization easier [Video 22, 14:42–16:27].

In PyTorch, the `nn.Sequential` module is useful for connecting different neural network layers sequentially [Video 22, 17:37–19:23]. A typical implementation of a shortcut connection involves adding the input `x` to the output of a layer, as shown in the code `x = x + layer_output` [Video 22, 22:01–23:48]. The `backward()` method in PyTorch automatically computes the necessary loss gradients during the backward pass for all layers involved [Video 22, 26:24–28:12]. Shortcut connections are fundamental to the architecture of modern LLMs [Video 22, 29:21–31:09].

---

# Chapter 23: Coding the Transformer Block


> *[Editorial: Continuing from "Shortcut Connections in LLM Architecture"]*

In this chapter, we explore the fundamental building block of LLMs: the Transformer block. Building on our previous discussions of its individual components, we will cover: the structure and purpose of the Transformer block, a recap of multi-head attention, the role of layer normalization, the function of Dropout, the feedforward neural network with Jalu activation, and the implementation of shortcut connections.

The Transformer block is the fundamental building block of GPT and other LLM architectures [Video 23, 01:30–03:14]. Within the Transformer block, we find several layers: layer normalization, masked multi-head attention, Dropout, a shortcut connection, another layer normalization, a feedforward neural network with Jalu activation, another layer of Dropout, and a final shortcut connection [Video 23, 01:30–03:14]. The Transformer block is repeated multiple times in LLM architectures; for instance, the GPT-2 architecture uses 12 repetitions of the Transformer block [Video 23, 02:58–04:44].

Before diving into the code, let's recap the key components of the Transformer block: masked multi-head attention, layer normalization, Dropout, the feedforward neural network, and the Jalu activation function [Video 23, 02:58–04:44].

In multi-head attention, the input, represented as matrix X, is multiplied by trainable query, key, and value matrices [Video 23, 04:25–06:11]. Multi-head attention involves multiple copies of these matrices, allowing for parallel attention computations [Video 23, 04:25–06:11]. The dot product between queries and keys yields attention scores, which are then normalized to produce attention weights [Video 23, 04:25–06:11]. These attention weights are multiplied by the values matrix to generate context vectors [Video 23, 04:25–06:11]. The primary goal of multi-head attention is to transform embedding vectors into context vectors [Video 23, 04:25–06:11]. Context vectors are a richer representation than embedding vectors because they capture not only the semantic meaning of a word but also its relationship to other tokens in the sentence [Video 23, 05:53–07:42]. Each attention head produces a separate context vector matrix, which are ultimately merged to form the final output of the multi-head attention layer [Video 23, 05:53–07:42].

Layer normalization normalizes layer outputs so that the mean is zero and the variance is one [Video 23, 07:20–09:08]. This normalization serves two critical purposes: it stabilizes training by preventing exploding or vanishing gradients during backpropagation, and it mitigates the issue of internal covariate shift by ensuring that inputs to a layer maintain consistent distributions across training iterations [Video 23, 07:20–09:08].

Dropout randomly turns off some of the layer outputs during training [Video 23, 08:48–10:36]. This technique improves generalization by preventing neurons from becoming overly reliant on specific inputs, forcing them to learn more robust representations [Video 23, 08:48–10:36].

The feedforward neural network within the Transformer block preserves the input dimension [Video 23, 10:16–12:04]. It typically involves a layer that expands the dimension (often by four times the embedding dimension) followed by a compression layer that returns it to the original embedding dimension [Video 23, 10:16–12:04]. This expansion and contraction allows for the exploration of a richer parameter space and the discovery of better relationships between parameters [Video 23, 10:16–12:04]. The Jalu activation function is used within this network [Video 23, 11:44–13:32].

The Jalu activation function differs from ReLU in two key ways: Jalu is not equal to zero for x less than zero, and it is differentiable at x equal to zero, making it smoother than ReLU [Video 23, 11:44–13:32]. Jalu helps solve the dead neuron problem, where a neuron can become inactive and stop learning if its output is negative and passes through ReLU, resulting in zero output [Video 23, 13:12–14:59]. With Jalu, even if the output is negative, it is not zero, allowing the neuron to continue learning [Video 23, 13:12–14:59]. This also helps in mitigating the vanishing gradient problem, where gradients become too small, halting the learning process [v23_c010, v23_c011].

Shortcut connections add the output of one layer to the output of a previous layer [Video 23, 16:09–17:56]. This provides an alternative path for gradient flow during backpropagation, which helps to make gradient flow more stable and prevents the vanishing gradient problem [Video 23, 16:09–17:56]. Pre-normalization layers are applied before the multi-head attention and before the feedforward neural network [Video 23, 29:22–31:07]. In contrast, older architectures like the original Transformer model applied layer normalization after the self-attention and feedforward neural network, a configuration known as post-LayerNorm [Video 23, 33:44–35:32].

---

# Chapter 24: Coding the 124 Million Parameter GPT-2 Model


> *[Editorial: Continuing from "Coding the Transformer Block"]*

In this chapter, we explore the assembly of the complete GPT architecture, focusing on coding the entire GPT model and understanding its constituent building blocks. Building on the previous lectures where we developed individual components like Layer Normalization, the Feed-Forward Neural Network, and the Transformer Block, we will now integrate these pieces to form a functional GPT model.

We will cover:
* Assembling the GPT architecture from previously coded components.
* Understanding the end-to-end workflow of the GPT model.
* Implementing the final output layer to generate logits.
* Running a 124 million parameter GPT-2 model locally.

The primary objective of the GPT model is to accept an input text and predict the subsequent word [Video 24, 02:57–04:43]. Today's lecture focuses on constructing the complete GPT architecture, coding the entire GPT model, and understanding its building blocks [Video 24, 00:00–01:48]. We have previously coded the individual elements within the Transformer block, such as Layer Normalization, the Feed-Forward Neural Network with a GELU activation, and shortcut connections [Video 24, 00:00–01:48]. The Transformer block itself is a crucial component of the entire GPT model [Video 24, 01:29–03:17].

The overall workflow of the GPT model involves several steps [Video 24, 04:24–06:12]. Input text is first tokenized into input IDs [v24_c002, v24_c004]. These input IDs are then converted into token embeddings, with an embedding size of 768 used for the smallest GPT-2 model [v24_c004, v24_c008, v24_c009]. Positional embeddings, also of size 768, are added to the token embeddings to create the input embeddings [v24_c004, v24_c010, v24_c011, v24_c012]. A Dropout layer is then applied to the input embeddings to help prevent overfitting [v24_c004, v24_c012, v24_c013, v24_c014, v24_c015].

The output from the Dropout layer is passed through the Transformer block [Video 24, 04:24–06:12]. The Transformer block incorporates Layer Normalization, which normalizes the embedding values for each token to have a mean of zero and a variance of one, enhancing training stability [v24_c001, v24_c004, v24_c015, v24_c016, v24_c019]. Within the Transformer block, the Masked Multi-Head Attention mechanism is central, converting embedding vectors into context vectors that determine the attention each token should pay to others [v24_c016, v24_c017, v24_c018]. Shortcut connections are also utilized within the Transformer block to aid gradient flow and prevent vanishing gradients [v24_c001, v24_c018, v24_c019, v24_c020]. Following the attention mechanism, a Feed-Forward Neural Network expands and contracts the dimensionality of the embeddings to allow for richer parameter exploration [v24_c001, v24_c019, v24_c020].

After the Transformer block, another Layer Normalization layer is applied [Video 24, 04:24–06:12]. Finally, an output head layer, which is a linear layer, processes the output to produce logits [Video 24, 04:24–06:12]. The resultant output from this final layer is referred to as the logits Matrix [Video 24, 33:46–35:32]. The vocabulary size for GPT-2 is 50257, and it employs a subword tokenizer called Byte Pair Encoding (BPE) [Video 24, 10:18–12:04]. The context size, which is the maximum number of tokens used to predict the next word, is also a critical parameter [Video 24, 13:12–15:00].

This lecture aims to assemble these components into a fully working version of the original 124 million parameter GPT-2 model [Video 24, 05:54–07:40]. We will demonstrate how to pass input text through this architecture and obtain the output on a local computer [Video 24, 05:54–07:40]. The goal today is to transition from the Transformer output to the final output tensor of the GPT model, enabling the prediction of the next word in the subsequent lecture [Video 24, 02:57–04:43]. The original GPT-2 architecture utilizes weight tying, meaning it reuses weights from the token embedding layer in its output layer [Video 24, 54:16–56:04].

---

# Chapter 25: Coding GPT-2 to Predict the Next Token


> *[Editorial: Continuing from "Coding the 124 Million Parameter GPT-2 Model"]*

In this chapter, we explore how to generate text from the output tensor of a GPT model. Building on the previous lectures where the Transformer block and the entire GPT model were coded, we will cover: understanding the LLM text generation process, transforming the output tensor into next word predictions, and implementing this logic in code.

An LLM generates tokens by taking a sequence of input tokens and predicting the next output token [Video 25, 00:00–01:49]. The model considers a `context size`, which is the maximum number of tokens it looks at before predicting the next one [Video 25, 00:00–01:49]. In the first iteration, given input tokens like "hello I am", the model predicts the next token [Video 25, 00:00–01:49]. This newly generated token is then appended to the input tokens for the subsequent iteration [Video 25, 01:28–03:15]. For example, if the model predicts "a" after "hello I am", the input for the next step becomes "hello I am a" [Video 25, 01:28–03:15]. This iterative process continues, appending generated tokens to the input, until a maximum number of new tokens are generated [Video 25, 01:28–03:15]. In the GPT-2 architecture, the `context size` was 1,024 tokens [Video 25, 01:28–03:15].

Recapping the GPT architecture, an input sentence is converted into token IDs, then token embeddings, and positional embeddings are added to create input embeddings [Video 25, 02:56–04:44]. After a Dropout layer, these embeddings are passed into the Transformer block [Video 25, 02:56–04:44]. The Transformer block's core is the multi-head attention mechanism, preceded by a normalization layer [Video 25, 05:52–07:40]. Following multi-head attention, there's a Dropout layer, a shortcut connection, another normalization layer, a feedforward neural network, another Dropout layer, and a final shortcut connection [Video 25, 05:52–07:40]. The output from the Transformer block then goes through a final normalization layer and an output head, which is a neural network that produces the output tensor [Video 25, 02:56–04:44].

The main goal now is to understand how to derive the prediction of the next word from this output tensor [Video 25, 04:25–06:12]. The output tensor has dimensions where the number of rows corresponds to the number of tokens in the input sequence (equal to the `context size`), and the number of columns equals the vocabulary size [Video 25, 07:21–09:08]. For instance, with a `context size` of four, there are four rows in the output tensor, each representing a prediction task for each input token [Video 25, 08:49–10:35].

When the `context size` is four, there are four input-output prediction tasks occurring simultaneously [Video 25, 08:49–10:35]. For the first prediction task, with "every" as input, the model predicts the next token [Video 25, 08:49–10:35]. This involves looking at the output `logits` for "every" and finding the index with the highest value [Video 25, 08:49–10:35]. This index corresponds to a token ID in the vocabulary, which represents the predicted next word [Video 25, 08:49–10:35]. This collection of output values for each token is called the `logits vector` [Video 25, 11:44–13:33]. Similarly, when "every effort" is the input, the model looks at the `logits` row corresponding to "effort" to predict the subsequent token [Video 25, 08:49–10:35]. This process continues for "every effort moves" as input, examining the `logits` row for "moves" to predict the next token [Video 25, 08:49–10:35]. The output tensor, therefore, contains `logits` for predicting the next token at each position in the input sequence [Video 25, 10:16–12:03].

---

# Chapter 26: Measuring the LLM Loss Function


> *[Editorial: Continuing from "Coding GPT-2 to Predict the Next Token"]*

In this chapter, we explore measuring the LLM loss function. Building on the LLM architecture developed in previous chapters, we will cover: defining a loss function, understanding text generation and evaluation, and calculating cross-entropy loss.

In traditional machine learning, loss functions are well-defined for tasks like regression (mean squared error) and classification (cross-entropy, hinge loss) [Video 26, 00:00–01:47]. However, for large language models (LLMs), defining how to measure performance is a crucial question [Video 26, 00:00–01:47]. The stage of building an LLM that centers around training the model to make sense of its next token predictions is known as Stage Two: Training [Video 26, 01:29–03:18].

To improve an LLM, we need a way to quantify its performance, especially when its output does not make sense [Video 26, 01:29–03:18]. This quantitative metric is the loss function, which quantifies how good or how bad our LLM performance is [Video 26, 02:56–04:44]. By defining a loss function, we can aim to minimize it, thereby improving the LLM's performance [Video 26, 02:56–04:44]. This process opens the door for integrating gradient descent-based backpropagation algorithms, converting the training problem into one previously solved in neural networks [Video 26, 02:56–04:44].

This lecture will cover the initial steps of text generation and text evaluation [Video 26, 02:56–04:44]. Text generation is the process of using an LLM or GPT-2 architecture to produce text [Video 26, 04:24–06:12]. Text evaluation involves defining a loss function to quantify the difference between what the LLM has generated and the desired output [Video 26, 02:56–04:44].

To recap text generation, we first specify a GPT configuration, which includes parameters like vocabulary size, context length, embedding dimension, number of attention heads, and the number of Transformer blocks [v26_c004, v26_c005]. The GPT model architecture takes input tokens, converts them into token embeddings, adds positional embeddings, and passes them through Transformer blocks [Video 26, 05:52–07:40]. The output of this process is a set of logits [Video 26, 07:21–09:10].

The GPT model architecture takes input tokens, converts them into token embeddings, adds positional embeddings, passes them through a Dropout layer, then through Transformer blocks, a final normalization layer, and returns logits [Video 26, 07:21–09:10]. The logits are the output from the GPT model before normalization, consisting of tokens and for each token, a number of columns equal to the vocabulary size [v26_c006, v26_c015, v26_c018]. The shape of the logits tensor is batch size, number of tokens, and vocabulary size [Video 26, 26:27–28:12].

An input tensor has rows corresponding to the number of batches, with each row containing tokens [Video 26, 08:48–10:39]. The target tensor has the same number of rows as batches, but each row contains multiple values because for each input, there are multiple prediction tasks, such as predicting the next word after each word in the input sequence [v26_c007, v26_c008]. The target values are the true values [Video 26, 07:21–09:10].

After processing the input, the LLM generates predicted token IDs, which are the output token IDs [v26_c013, v26_c014, v26_c019]. This is achieved by passing the input through the architecture, applying softmax, and extracting the index with the highest probability using the argmax function [Video 26, 26:27–28:12].

The target is the desired output, while the actual output is what the model currently produces [Video 26, 29:21–31:11]. The goal of training is to minimize the difference between these [Video 26, 29:21–31:11]. A loss function is defined between the target and actual outputs to measure this difference, aiming to make them as close as possible [Video 26, 29:21–31:11].

The model outputs a probability tensor indicating the likelihood of the next token, and target indices represent the correct token IDs for the desired output [Video 26, 29:21–31:11]. Even if the LLM is not trained, probabilities are collected at the indices corresponding to the target tokens; these probabilities are expected to be low initially [Video 26, 30:48–32:37]. The goal of training is to make the probabilities corresponding to the target indices as close to one as possible, ensuring the model's predicted tokens align with the target tokens [v26_c023, v26_c026, v26_c030].

For optimization and mathematical convenience, the logarithm of these probabilities is taken, and then the average of these logarithms is calculated [Video 26, 33:46–35:31]. The negative of this average forms the negative log likelihood, which is equivalent to cross-entropy loss [v26_c024, v26_c025]. This cross-entropy loss should be minimized and be as close to zero as possible [Video 26, 36:41–38:30]. The objective is to minimize the negative log likelihood (cross-entropy loss) to ensure the model's predictions closely match the target tokens [Video 26, 38:10–39:56].

Perplexity is another metric that measures how well the probability distribution predicted by the model matches the actual distribution of words in the dataset [Video 26, 49:53–51:41]. In this sense, perplexity offers a more interpretable way to understand model uncertainty in predicting the next token [Video 26, 51:20–53:07].

---

# Chapter 27: Evaluating LLM Performance on Real Datasets


> *[Editorial: Continuing from "Measuring the LLM Loss Function"]*

In this chapter, we explore evaluating LLM performance on real datasets. Building on the concepts of LLM architecture and loss calculation from previous chapters, we will cover:

*   Data preparation for a real-world dataset
*   Splitting data into training and validation sets
*   Constructing input-output pairs for auto-regressive models
*   Processing data using a data loader
*   Calculating training and validation losses

We are currently in stage two of building an LLM, which focuses on training or pre-training a large language model [Video 27, 00:00–01:47]. In this stage, we learn how to train a large language model [Video 27, 00:00–01:47]. Previously, we covered data preparation, the attention mechanism, and LLM architecture [Video 27, 00:00–01:47]. We also examined how to calculate the cross-entropy loss for an LLM [v27_c001, v27_c002].

This lecture will be a hands-on session where we collect data from a storybook, make predictions using a pre-built LLM, and measure the model's loss against the actual data [Video 27, 00:00–01:47]. In the prior lecture, we used simple examples with two inputs: "every effort moves" and "I really like" [v27_c001, v27_c002]. We predicted outputs and calculated the loss between these outputs and the target values [Video 27, 01:29–03:15]. Today, we will calculate training and validation losses on an entire dataset and split the dataset into training and validation sets [Video 27, 01:29–03:15].

After this lecture, you will be able to take any storybook or dataset, perform a forward pass with your LLM, get the outputs, and calculate the loss based on the true values [Video 27, 01:29–03:15]. The code provided will enable this for any dataset you choose [Video 27, 01:29–03:15]. We have not yet started the training procedure itself, but in the next lecture, we will explore the LLM training function and delve into backpropagation [Video 27, 02:56–04:44].

The dataset we will use is "The Verdict," a book by Edith Wharton published in 1906 [Video 27, 02:56–04:44]. This book is publicly available and relatively short, making it suitable for a fast demonstration [Video 27, 02:56–04:44]. The dataset contains approximately 20,000 characters [Video 27, 02:56–04:44].

First, we will convert this dataset into tokens using a subword-based tokenization scheme called Byte Pair Encoding (BPE) [v27_c003, v27_c004]. In BPE, even individual characters or pairs of letters, like "T" or "TH", can be tokens [v27_c003, v27_c004]. Using BPE, the 20,000 characters in the dataset become approximately 5,000 tokens [Video 27, 04:26–06:12]. We will use the `tiktoken` library, which is the same encoder used by OpenAI [Video 27, 04:26–06:12]. You can use any publicly available book as your dataset [Video 27, 04:26–06:12].

The next step is to divide the dataset into training and validation sets, a standard practice in machine learning [Video 27, 04:26–06:12]. The training loss alone is not sufficient; we need to evaluate how the LLM performs on unseen text [Video 27, 04:26–06:12]. We will use a simple split, reserving the first 90% of the data for training and the remaining 10% for validation [v27_c004, v27_c005].

Constructing input-output pairs for LLMs differs from other machine learning tasks because LLMs are auto-regressive models [Video 27, 05:52–07:39]. We do not rely on pre-labeled data; instead, input-output pairs are derived directly from the text itself [Video 27, 05:52–07:39].

To create these pairs, we will use a data loader to chunk the training and validation data [Video 27, 05:52–07:39]. The data loader will process the input into batches [Video 27, 39:36–41:23]. For instance, a batch might contain two inputs (X1, X2), each with 256 tokens, and their corresponding outputs (Y1, Y2) [Video 27, 39:36–41:23]. The context size we will use is defined as the context size for the data loader [Video 27, 29:20–31:09]. We can also set a stride, which determines how many steps to leave before creating the next input [Video 27, 35:13–37:00]. Additionally, the `drop_last` parameter can be set to True to discard the last batch if it's smaller than the full batch size [Video 27, 38:09–39:57]. The `shuffle` parameter shuffles the dataset order when batches are created [Video 27, 38:09–39:57].

Within the GPT architecture, the Transformer block is the core component [Video 27, 16:08–17:56]. This block utilizes multi-head attention to transform input embedding vectors into context vectors [Video 27, 16:08–17:56]. Context vectors are more informative than input embeddings because they capture not only the semantic meaning of a token but also how it relates to other tokens in the sequence, including the attention paid to those other tokens [Video 27, 17:36–19:24].

After the GPT architecture produces the logits tensor, it needs to be converted into a probability tensor [Video 27, 20:32–22:18]. This conversion ensures that the probabilities for each token sum to one, allowing us to identify the model's prediction based on the highest probability [Video 27, 20:32–22:18]. The output logits are not normalized by default [Video 27, 20:32–22:18].

We use the cross-entropy loss to quantify the difference between the LLM's predicted probabilities and the actual target values [Video 27, 22:05–23:48]. This involves taking the logarithm of the probabilities corresponding to the target token indices, summing these log values, and then calculating the negative of the mean [Video 27, 23:29–25:18]. The objective during training is to minimize this loss [Video 27, 24:57–26:44].

When processing inputs in batches, the logits tensors from each input are flattened and merged [v27_c018, v27_c019]. Softmax is then applied to convert these logits into probabilities [Video 27, 26:25–28:11]. The target tokens for all inputs within the batch are also stacked together [Video 27, 26:25–28:11]. Finally, the cross-entropy loss is computed for each input in the batch, and these individual losses are summed to obtain the total batch loss [Video 27, 27:53–29:41].

The output logits from the GPT architecture are not normalized [Video 27, 20:32–22:18]. To convert these logits into probabilities, we apply the softmax function [Video 27, 26:25–28:11]. The cross-entropy loss calculation involves taking the logarithm of the probabilities associated with the target token indices [Video 27, 23:29–25:18]. We then sum these log values and take the negative of their mean, a process also known as the negative log likelihood [Video 27, 23:29–25:18]. The goal is to minimize this negative log likelihood [Video 27, 24:57–26:44].

When calculating the loss for a batch, the logits tensor is flattened and merged [v27_c018, v27_c019]. Softmax is applied to convert the logits into probabilities [Video 27, 26:25–28:11]. The target tokens for the entire batch are stacked [Video 27, 26:25–28:11]. The cross-entropy loss is then calculated for each input in the batch, and these losses are summed to get the total batch loss [Video 27, 27:53–29:41]. The output logits are referred to as the output logits [v27_c032, v27_c033].

---

# Chapter 28: Coding the Entire LLM Pre-training Loop


> *[Editorial: Continuing from "Evaluating LLM Performance on Real Datasets"]*

In this chapter, we explore the implementation of the LLM pre-training loop. Building on the understanding of how to calculate training and validation losses from the previous chapter, we will cover:

*   Data preparation for pre-training, including creating input and target pairs.
*   Passing data through the LLM architecture to obtain output logits.
*   Calculating the loss using cross-entropy.
*   Implementing the backward pass and gradient descent for model updates.
*   Managing training epochs and handling potential overfitting.
*   Exploring decoding strategies for generating text.

To begin the LLM pre-training stage, we first need to understand how to calculate the training and validation losses [Video 28, 00:00–01:48]. This involves comparing the LLM's output with the target values to determine the loss function [Video 28, 00:00–01:48]. For our example, we will use the book "The Verdict," an open-source dataset comprising approximately 5,000 tokens [Video 28, 00:00–01:48].

The first step is to divide this dataset into training and validation sets, using 90% for training and the remaining 10% for validation [Video 28, 01:29–03:17]. Once the training data is available, it must be divided into input and target pairs [Video 28, 01:29–03:17]. Since LLMs are autoregressive models without explicit labels, a special method is employed using a data loader to create these input and target pairs [Video 28, 01:29–03:17].

The data loader examines the dataset and generates these input and target pairs [Video 28, 01:29–03:17]. For instance, a batch might contain two samples, each with four tokens for the input and corresponding targets [Video 28, 01:29–03:17]. The context size determines how many tokens are considered before predicting the next one [Video 28, 01:29–03:17]. In the target, each token is shifted one position to the right compared to the input [Video 28, 02:57–04:45]. This shifting creates the target values that the LLM aims to predict [Video 28, 02:57–04:45].

We can visualize this process with a context size of four, where the first input consists of the first four tokens, and the next input consists of the subsequent four tokens [Video 28, 02:57–04:45]. The stride, which is typically equal to the context size, dictates the overlap between consecutive inputs [Video 28, 02:57–04:45]. For each input, the corresponding target is generated by shifting the input sequence to the right [Video 28, 02:57–04:45]. A batch will contain multiple such input and target pairs [Video 28, 02:57–04:45].

After preparing the input and target pairs, the next step is to obtain the LLM output [Video 28, 04:24–06:11]. This is achieved by passing batches of input data through the LLM architecture [Video 28, 04:24–06:11]. The LLM architecture includes tokenization, embedding, positional embedding, a dropout layer, and the Transformer block [Video 28, 04:24–06:11]. The Transformer block itself contains multiple layers, including normalization, multi-head attention, dropout, shortcut connections, and feedforward networks [Video 28, 04:24–06:11]. Following the Transformer block, another normalization layer is applied, leading to an output head or neural network that produces the logit tensor [Video 28, 04:24–06:11].

The shape of the logit tensor is important; for a batch with two samples, each containing four tokens, and a vocabulary size of 50257, the tensor shape would be 2x4x50257 [Video 28, 05:53–07:39]. This logit tensor is then flattened by merging the samples within the batch, resulting in a tensor with dimensions such as 8x50257 [Video 28, 05:53–07:39].

To calculate the loss, we first apply the softmax function to the logit tensor to convert it into a vector of probabilities [Video 28, 05:53–07:39]. Subsequently, we employ the cross-entropy loss, which calculates the negative log likelihood between the predicted probabilities and the actual target tokens [Video 28, 08:48–10:36]. This cross-entropy loss quantifies how well the LLM's predictions align with the ground truth [Video 28, 08:48–10:36].

Our objective in the pre-training loop is to minimize this loss function as much as possible [Video 28, 10:16–12:03]. This minimization is achieved through gradient descent, an optimization algorithm that updates the model's weights [Video 28, 20:33–22:20]. Specifically, we will use AdamW, a variation of Adam that incorporates weight decay [v28_c015, v28_c022]. The process involves performing a backward pass to calculate the gradients of the loss with respect to the model parameters [v28_c008, v28_c009]. These gradients indicate the direction and magnitude of change needed for each parameter to reduce the loss [Video 28, 11:44–13:31].

One epoch represents a complete pass through the entire training dataset [Video 28, 10:16–12:03]. During training, we iterate through multiple epochs, continuously updating the model's parameters to minimize the loss function [Video 28, 10:16–12:03]. The goal is to reach the minima of the loss function landscape, where the loss is minimized [Video 28, 13:12–15:00].

During the optimization process, we need to consider various parameters, such as the learning rate, batch size, and the number of epochs, which are referred to as hyperparameters [Video 28, 32:17–34:06]. These hyperparameters require tuning to achieve optimal performance [Video 28, 32:17–34:06].

It is crucial to monitor the training and validation losses to detect potential issues like overfitting [Video 28, 35:12–36:59]. Overfitting occurs when the model memorizes the training data too well, leading to poor generalization on unseen data [Video 28, 38:09–39:56]. If the training loss continues to decrease while the validation loss starts to increase, it is a classic sign of overfitting [Video 28, 35:12–36:59].

After the model has been trained, we can use various decoding strategies to generate text [Video 28, 41:04–42:52]. These strategies, such as temperature scaling, influence the randomness and creativity of the generated output [Video 28, 41:04–42:52].

---

# Chapter 29: Temperature Scaling in Large Language Models


> *[Editorial: Continuing from "Coding the Entire LLM Pre-training Loop"]*

In this chapter, we explore temperature scaling in Large Language Models (LLMs). Building on the previous chapter's focus on training an LLM from scratch, we will cover: the concept of temperature scaling, its purpose in controlling output randomness, the underlying probabilistic sampling mechanisms, and the effect of temperature on probability distributions.

The primary goal of temperature scaling is to reduce randomness in output tokens and ensure they make sense [Video 29, 00:00–01:49]. Previously, the generated token was selected corresponding to the largest probability score, a method known as greedy decoding [v29_c002, v29_c006]. However, selecting the token with the largest probability score leads to a lot of randomness and diversity in the generated text [Video 29, 02:56–04:47]. To address this, temperature scaling and top-k sampling are techniques used to control randomness [Video 29, 02:56–04:47].

The main idea behind temperature scaling is to replace the argmax operation with probabilistic sampling [v29_c003, v29_c007]. Instead of deterministically choosing the token with the highest probability, probabilistic sampling involves selecting the next token from a probability distribution, which introduces randomness and diversity into the generated text [v29_c003, v29_c007, v29_c008]. This sampling is performed according to the probability score, rather than blindly choosing the token ID with the highest probability value [Video 29, 04:24–06:14].

Sampling from a distribution means that while we cannot predict the exact value, we can anticipate that most samples will be close to the mean, with fewer samples occurring at the distribution's tails [Video 29, 04:24–06:14]. The probability distribution used for this sampling is the multinomial probability distribution [v29_c004, v29_c005]. This distribution is applicable when there are K possible mutually exclusive outcomes, each with a corresponding probability, such as the next token in a sequence where any token from the vocabulary is a possible outcome [v29_c004, v29_c005].

Temperature scaling is a technique applied to the logits before they are converted into probabilities by the softmax function [v29_c002, v29_c010, v29_c011]. Logits are the raw output values from the model before the softmax function is applied [v29_c002, v29_c010, v29_c011, v29_c013, v29_c014, v29_c017]. The softmax function then converts these logits into a probability distribution where all values are between 0 and 1 and sum up to 1 [v29_c002, v29_c007, v29_c011, v29_c012, v29_c013, v29_c017].

Temperature scaling is described as a fancy way of dividing the logits by a number greater than zero [Video 29, 14:41–16:28]. The temperature value modifies the shape of the probability distribution generated by the softmax function [v29_c011, v29_c012, v29_c013, v29_c014, v29_c015, v29_c016, v29_c017, v29_c018]. When the temperature is low, for example, 0.1, the probability distribution becomes sharper, concentrating probability on the most likely tokens [v29_c013, v29_c015, v29_c017]. This is demonstrated by the code snippet: `next token logits 2 is equal to next token logits divided by 0.1` [Video 29, 17:36–19:25].

Conversely, when the temperature is high, for instance, 5, the probability distribution flattens, giving more uniform probability to all tokens [v29_c014, v29_c016, v29_c017]. An example of this is shown in the code: `next token logits three I'm dividing the next token logits by five` [Video 29, 19:05–20:52]. Increasing the temperature leads to higher entropy, resulting in a more flattened and diffused probability distribution where tokens have more equal probabilities [v29_c016, v29_c017, v29_c018]. Lowering the temperature leads to lower entropy, resulting in sharper distributions where one token is significantly more probable [v29_c016, v29_c017, v29_c018].

In essence, temperature scaling allows for control over the randomness and diversity of the LLM's output by adjusting the probability distribution of the next token prediction [v29_c001, v29_c003, v29_c011, v29_c017, v29_c018].

---

# Chapter 30: Top-K Sampling


> *[Editorial: Continuing from "Temperature Scaling in Large Language Models"]*

In this chapter, we explore Top-K sampling as a strategy for LLM decoding. Building on the concepts of LLM decoding strategies and temperature scaling from previous discussions, we will cover: the naive decoding strategy, probabilistic sampling using multinomial distributions, the effects and limitations of temperature scaling, and the implementation and benefits of Top-K sampling.

LLM decoding strategies are employed to reduce randomness in generated text [Video 30, 00:00–01:49]. The naive decoding strategy involves selecting the token with the highest probability score as the next token [Video 30, 00:00–01:49]. However, this deterministic approach can lead to random and nonsensical output because it overemphasizes the token with the maximum probability [Video 30, 01:28–03:15].

A more effective approach is probabilistic sampling, where the next token is sampled from a probability distribution [Video 30, 01:28–03:15]. This is achieved using a multinomial distribution, which samples the next token proportional to its probability score [Video 30, 01:28–03:15]. This method allows for more creativity and control over randomness in LLM output compared to deterministic prediction [Video 30, 02:57–04:46].

Temperature scaling is a technique used in conjunction with probabilistic sampling [Video 30, 00:00–01:49]. It involves dividing the logits by a temperature value before applying the softmax function [Video 30, 02:57–04:46]. Increasing the temperature leads to a more uniform probability distribution, where all tokens have a similar chance of being selected [Video 30, 02:57–04:46]. Conversely, a very low temperature results in a sharper distribution, favoring a single token [Video 30, 02:57–04:46].

However, temperature scaling alone has a significant issue: even completely random tokens can retain a probability of being selected as the next token [Video 30, 04:26–06:13]. This means that all tokens remain in consideration, which is undesirable when we want to ensure coherence and relevance [Video 30, 04:26–06:13].

To address this limitation, Top-K sampling is introduced [Video 30, 04:26–06:13]. Top-K sampling restricts the selection of the next token to only the top K most likely tokens, excluding all others [v30_c004, v30_c005]. The implementation involves replacing the logits of tokens not within the top K with negative infinity before applying the softmax function [v30_c005, v30_c008, v30_c011, v30_c016]. When softmax is applied, these negative infinity values effectively become zero, ensuring that only the top K tokens have a chance to be selected [Video 30, 05:53–07:39]. For instance, the `torch.where` function can be used to replace logits below a certain threshold with negative infinity [v30_c007, v30_c008]. The `t.topK` function can identify these top K values [Video 30, 08:49–10:37]. This process removes tokens that are highly unlikely to be relevant, such as 'pizza' in the context of 'every effort moves you' [Video 30, 05:53–07:39].

The workflow for Top-K sampling with temperature scaling and multinomial distribution begins with the logits tensor from the LLM output [Video 30, 11:44–13:30]. Top-K sampling is then applied, retaining only the K logits with the highest values and replacing others with negative infinity [v30_c009, v30_c015]. Subsequently, the remaining logits are divided by the temperature, followed by the softmax function [v30_c009, v30_c016]. Finally, a token is sampled from the resulting multinomial distribution [v30_c009, v30_c016].

These probabilistic decoding strategies, including Top-K sampling, are crucial for avoiding overfitting [v30_c014, v30_c015, v30_c016]. Because the sampling process is probabilistic, the LLM is less likely to memorize specific passages when predicting subsequent words [v30_c014, v30_c015, v30_c016]. Generation can also stop early if an end-of-sequence token is encountered; otherwise, generation continues until a specified condition is met [Video 30, 16:08–17:55].

---

# Chapter 31: Saving and Loading PyTorch Model Weights


> *[Editorial: Continuing from "Top-K Sampling"]*

In this chapter, we explore the essential techniques for saving and loading PyTorch model weights. Building on our previous work in pre-training and fine-tuning LLMs, we will cover:

*   The importance of saving and loading model weights.
*   Using `torch.save` and `model.state_dict`.
*   Loading model weights into a new model instance.
*   Saving and loading optimizer states.

Saving and loading model weights is crucial for managing large language models, as it helps to save memory and time [Video 31, 00:00–01:49]. This process is particularly important when dealing with the massive scale of LLMs that we have been building [Video 31, 00:00–01:49].

PyTorch provides two primary functions for this purpose: `torch.save` and `model.load_state_dict` [Video 31, 01:30–03:16]. When we want to save the parameters of a model, such as our GPT model, we utilize `torch.save` [Video 31, 02:57–04:45]. This function takes two main arguments: the model's state dictionary and the filename where the parameters will be stored [Video 31, 02:57–04:45]. The `model.state_dict()` method returns a dictionary that maps each layer of the model to its corresponding parameters [Video 31, 02:57–04:45]. This state dictionary is a Python dictionary object that maps each layer to its parameter tensor [Video 31, 02:57–04:45]. For instance, we can save the parameters of a GPT model with 124 million parameters to a file named 'model.pth' using `torch.save(model.state_dict(), 'model.pth')` [Video 31, 04:25–06:12]. The `.pth` file extension is a common convention for PyTorch files, although any extension can technically be used [Video 31, 04:25–06:12].

Collaborators can then load these saved parameters into their own instance of the model [Video 31, 05:53–07:39]. To do this, they would first create an instance of the GPT model class and then use `model.load_state_dict(torch.load('model.pth'))` [v31_c004, v31_c005]. This command loads the parameters from the 'model.pth' file into the model's state dictionary [Video 31, 04:25–06:12]. Loading pre-trained weights significantly reduces the need for extensive training from scratch [Video 31, 10:17–12:05]. Saving and loading model weights also prevents data loss if a session is interrupted and saves time when resuming work [Video 31, 05:53–07:39].

Beyond just model parameters, it is also necessary to save the state of the optimizer, especially for adaptive optimizers like Adam or AdamW [v31_c005, v31_c006]. These optimizers maintain historical data, such as past gradients and squared gradients, which are essential for resuming training effectively [v31_c005, v31_c006]. Adaptive optimizers store additional parameters for each model weight and use historical data to adjust learning rates [Video 31, 07:22–09:08]. Therefore, saving this optimizer state is crucial for continued training [Video 31, 07:22–09:08].

We can save both the model's state dictionary and the optimizer's state dictionary into a single file using `torch.save` [Video 31, 08:49–10:36]. For example, `torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict()}, 'model_and_optimizer.pth')` saves both components to 'model_and_optimizer.pth' [Video 31, 08:49–10:36]. When loading such a checkpoint, it's important to load the model parameters first, followed by the optimizer state [Video 31, 10:17–12:05]. This is achieved by first loading the checkpoint dictionary and then using `model.load_state_dict(checkpoint['model'])` and `optimizer.load_state_dict(checkpoint['optimizer'])` [Video 31, 10:17–12:05]. The `optimizer.state_dict()` method returns the current state of the optimizer [Video 31, 08:49–10:36].

---

# Chapter 32: Loading Pre-trained Weights from OpenAI GPT-2


> *[Editorial: Continuing from "Saving and Loading PyTorch Model Weights"]*

In this chapter, we explore loading pre-trained OpenAI GPT-2 weights into our custom GPT architecture. Building on the foundational GPT model and pre-training loop developed in previous chapters, we will cover:

*   Understanding the GPT architecture and its components.
*   The process of downloading and preparing OpenAI's GPT-2 weights.
*   Integrating these pre-trained weights into our PyTorch implementation.
*   Examining the structure of the model's parameters.

We begin by acknowledging the progress made in the series, including defining loss functions, implementing the LLM pre-training loop, and integrating decoding strategies like temperature scaling and top-k sampling to mitigate overfitting [Video 32, 00:00–01:47]. While our previous attempts at training generated text that lacked coherence due to small datasets, this lecture aims to significantly improve text generation quality by leveraging OpenAI's publicly released GPT-2 weights [v32_c001, v32_c002]. OpenAI has made these weights available, which is crucial as training such models can cost millions of dollars [v32_c002, v32_c003].

OpenAI originally saved the GPT-2 weights in TensorFlow checkpoint format, necessitating the installation of TensorFlow alongside PyTorch for our implementation [Video 32, 02:56–04:44]. We also install the `tqdm` library to monitor download progress [v32_c003, v32_c004]. The recommended versions are TensorFlow 2.15 or greater and `tqdm` 4.66 or greater [Video 32, 04:25–06:13].

Downloading the GPT-2 weights involves obtaining seven files, totaling approximately 500 megabytes [Video 32, 04:25–06:13]. However, simply downloading these files is insufficient; pre-processing steps are required to extract parameters and format them for integration with our GPT architecture [v32_c004, v32_c005].

The code provided includes a `GPTDownload3` class with a main function `download_and_load_gpt2` [Video 32, 05:52–07:40]. This function orchestrates two primary tasks: first, downloading the seven necessary files from a source like Kaggle and saving them locally [Video 32, 05:52–07:40]. Second, it utilizes a helper function, `load_gpt2_params_from_tf_checkpoint`, to extract parameters from the TensorFlow checkpoint files [Video 32, 05:52–07:40]. These extracted parameters are then stored in a dictionary named `params` with a specific, predefined format [Video 32, 05:52–07:40].

The model configuration, often found in a file like `config.json` or `hparams.json`, specifies key parameters of the GPT-2 model [v32_c007, v32_c008, v32_c009]. These include the vocabulary size, which for GPT-2 is 50257, and the context size, typically 1024 for the smallest model, determining the maximum number of positions for which positional embeddings are needed [v32_c008, v32_c013]. The embedding dimension is consistently 768, meaning each token ID is converted into a 768-dimensional vector [v32_c008, v32_c013]. The number of attention heads (`n_heads`) and the number of Transformer blocks (`n_layer`) are also critical configuration parameters [Video 32, 10:17–12:04].

The vocabulary mapping is essential, where each token ID corresponds to a specific token [Video 32, 10:17–12:04]. OpenAI uses a special convention called `g-dot` to signify the end of one token and the beginning of a new one, akin to a space marker [Video 32, 08:49–10:36]. The token embeddings themselves form a matrix of size 50257 rows by 768 columns [Video 32, 17:36–19:23]. Positional embeddings are generated up to the context size (e.g., 1024), and each also has a dimension of 768 to allow for addition with token embeddings [Video 32, 17:36–19:23].

The `params` dictionary contains weights for various layers of the Transformer architecture [v32_c010, v32_c011, v32_c012, v32_c014, v32_c015, v32_c016, v32_c017]. This includes weights for the token embeddings, positional embeddings, and multiple Transformer blocks [v32_c010, v32_c013, v32_c014]. Each Transformer block comprises multi-head attention, a feed-forward neural network, and layer normalization [v32_c011, v32_c012, v32_c014, v32_c015, v32_c016, v32_c017]. The multi-head attention mechanism uses queries, keys, and values to process the input sequence [v32_c011, v32_c014, v32_c015]. The feed-forward network consists of an expansion and contraction phase [v32_c012, v32_c016]. Layer normalization, including its trainable scale and shift parameters, is applied to stabilize training [v32_c012, v32_c017].

Interestingly, the concept of weight tying is employed, where the same token embedding weights are reused for constructing the output head layer [Video 32, 41:05–42:53]. This means the weights used to convert token IDs into embeddings are also used in the final layer that predicts the next token probabilities [Video 32, 41:05–42:53]. The `params` dictionary is structured to hold these weights, with specific keys corresponding to different parts of the model, such as `transformer.wte` for token embeddings and `transformer.wpe` for positional embeddings [v32_c018, v32_c019, v32_c020]. The weights for the Transformer blocks are nested under `transformer.h`, with each block indexed sequentially [v32_c018, v32_c020]. The final output layer weights are typically found under `lm_head.weight` [Video 32, 41:05–42:53].

---

# Chapter 33: Introduction to LLM Fine-tuning


> *[Editorial: Continuing from "Loading Pre-trained Weights from OpenAI GPT-2"]*

In this chapter, we explore the process of LLM fine-tuning. Building on the pre-training stage of LLMs, we will cover:

*   The necessity and definition of fine-tuning.
*   Practical examples and categories of fine-tuning.
*   An introduction to parameter-efficient fine-tuning methods.
*   A workflow for classification fine-tuning using a practical dataset.

We have completed stage one, which involved understanding the LLM architecture, attention mechanism, data preparation, and sampling, as well as stage two, which covered pre-training the LLM, model evaluation, and loading pre-trained weights [Video 33, 00:00–01:48]. Now, we are ready to move to the final stage of building a large language model: fine-tuning [Video 33, 00:00–01:48].

While a pre-trained LLM can produce sensible outputs on general data, it may not perform well on specific tasks [Video 33, 01:28–03:16]. For instance, a company might want to create a chatbot using its own internal data, or an educational company might wish to develop an app based on its specific curriculum [Video 33, 01:28–03:16]. In such cases, the generic data used for pre-training is insufficient [Video 33, 01:28–03:16]. Fine-tuning adapts a pre-trained model to a specific task by training it again on additional, domain-specific data [Video 33, 01:28–03:16]. The formal definition of fine-tuning is adapting a pre-trained model to a specific task by training the model again on fine-tune on additional data [Video 33, 01:28–03:16]. This process involves training the model again, meaning its weights and biases, which were optimized during pre-training, will be further adjusted using the new dataset [Video 33, 02:57–04:44].

A schematic of the fine-tuning process shows a pre-trained large language model being further trained on a custom dataset to produce a fine-tuned large language model [Video 33, 02:57–04:44]. Fine-tuning LLMs involves the additional training of a pre-existing model using a smaller, domain-specific dataset [Video 33, 02:57–04:44]. This additional training allows the model to adapt its parameters, weights, and biases to better suit the specific task [Video 33, 02:57–04:44].

As a practical example, consider creating a chatbot that mimics a specific person's writing style and tone [Video 33, 04:24–06:11]. If you have a website, blog, or publications, you can use this data to train a pre-trained model [Video 33, 04:24–06:11]. The goal is for the resulting chatbot to speak in your tone and use grammatical sentences similar to how you write [Video 33, 05:55–07:40]. This is achieved by feeding your personal data to the model and training it again, a process known as fine-tuning [Video 33, 05:55–07:40]. Another example is creating a chatbot to answer queries about your research publications by feeding it specific data from those publications [Video 33, 05:55–07:40].

There are different categories of fine-tuning [Video 33, 07:20–09:09]. Instruction fine-tuning is more common and involves training the language model on a set of tasks using specific instructions [Video 33, 07:20–09:09]. Examples include training a model to identify spam or translate text into German [Video 33, 07:20–09:09]. Classification fine-tuning, on the other hand, is where the model classifies input into categories, often without explicit instructions [Video 33, 08:49–10:35]. Examples include classifying emails as spam or not spam, or performing sentiment classification (e.g., angry, sad, happy) [v33_c007, v33_c008].

For scenarios with limited computational resources, parameter-efficient fine-tuning (PEFT) methods are available [Video 33, 11:44–13:33]. Parameter-efficient fine-tuning is a form of instruction fine-tuning that is more efficient than full fine-tuning [Video 33, 11:44–13:33]. In PEFT, only a subset of parameters is updated, while the rest are frozen [Video 33, 11:44–13:33]. Methods like LoRA (Low-Rank Adaptation) achieve this by fine-tuning two smaller matrices that approximate a larger weight matrix, instead of fine-tuning all weights [v33_c009, v33_c010]. QLoRA (Quantized LoRA) is a memory-efficient iteration of LoRA that quantizes the weights of the LoRA adapters to lower precision [Video 33, 13:12–14:59].

Let's walk through a classification fine-tuning workflow using the SMS Spam Collection Dataset [v33_c010, v33_c011]. This dataset contains a large list of emails, both spam and non-spam (ham) [Video 33, 16:09–17:54]. The workflow includes downloading the dataset, pre-processing it, creating data loaders, initializing an LLM, loading pre-trained weights, modifying the model for fine-tuning, implementing evaluation utilities, fine-tuning the model, evaluating it, and finally using it on new data [v33_c011, v33_c018].

Pre-processing involves dataset balancing and label encoding [v33_c014, v33_c015]. Dataset balancing means making the number of instances in each class equal; for the SMS spam dataset, this involves subsampling the 'ham' (non-spam) class to match the number of 'spam' instances [v33_c014, v33_c018]. Label encoding assigns numerical values to categorical labels, mapping 'ham' to 0 and 'spam' to 1 [Video 33, 20:33–22:20]. The data is then split into training (70%), validation (10%), and testing (20%) sets [v33_c015, v33_c016, v33_c017].

Model augmentation for classification involves modifying the end of a pre-trained LLM architecture with an additional neural network layer that has a softmax output to enable classification tasks [v33_c018, v33_c019]. The SMS Spam Collection dataset is sourced from various places, including a UK forum and the National University of Singapore [Video 33, 16:09–17:54]. 'Ham' refers to no spam messages [v33_c012, v33_c013].

---

# Chapter 34: Data Loaders for Classification Fine-tuning


> *[Editorial: Continuing from "Introduction to LLM Fine-tuning"]*

In this chapter, we explore the creation and utilization of data loaders for classification fine-tuning tasks. Building on the concepts of fine-tuning and data preprocessing from previous chapters, we will cover:

*   The process of preparing data for classification tasks.
*   Implementing custom PyTorch Dataset classes.
*   Configuring and using PyTorch DataLoaders for efficient data handling.
*   Understanding batch dimensions and calculating the number of batches.

We begin by revisiting the concept of fine-tuning, which involves adapting a pre-trained model to a specific task by training it on additional data [Video 34, 00:00–01:47]. Specifically, we are focusing on classification fine-tuning, using email classification as our example task [Video 34, 00:00–01:47]. The goal is to classify emails as either spam or not spam (ham) [Video 34, 00:00–01:47].

In the previous lecture, we downloaded and preprocessed the email dataset [Video 34, 01:29–03:15]. This dataset, sourced from the UC Irvine machine learning repository, contained both spam and ham emails [Video 34, 01:29–03:15]. We observed that the dataset was imbalanced, with significantly more ham emails than spam emails [Video 34, 01:29–03:15]. To address this, we balanced the dataset by randomly sampling ham emails to match the number of spam emails [Video 34, 01:29–03:15]. We then encoded the labels, with 'ham' becoming 0 and 'spam' becoming 1 [Video 34, 01:29–03:15]. Finally, the data was split into training, validation, and testing sets, with 70% for training, 10% for validation, and 20% for testing [Video 34, 01:29–03:15]. At this stage, we have CSV files for each of these splits [Video 34, 01:29–03:15].

The next crucial step before feeding data into a large language model architecture is to create data loaders [Video 34, 02:56–04:44]. Data loaders are essential for managing data effectively, allowing for easy access to samples, batch processing, and parallel processing [Video 34, 02:56–04:44]. PyTorch provides `Dataset` and `DataLoader` classes that facilitate these operations [Video 34, 02:56–04:44].

Our objective is to transform raw text data into input-target pairs that can be fed into the model in batches [Video 34, 04:24–06:13]. A key challenge is that text messages in the dataset have varying lengths [Video 34, 05:52–07:40]. To create uniform batches, all text sequences must have the same length [Video 34, 05:52–07:40]. One approach is to truncate longer sequences to match the shortest length, but this risks losing valuable information [Video 34, 05:52–07:40]. Alternatively, shorter sequences can be padded to match a target length [Video 34, 07:20–09:08].

Tokenization is the process of converting text into numerical representations, specifically token IDs [Video 34, 08:49–10:35]. We will use a tokenizer, such as a BPE (Byte Pair Encoding) tokenizer, which is a subword tokenizer [Video 34, 08:49–10:35]. The vocabulary consists of tokens, and each token has an associated token ID [Video 34, 10:16–12:05]. For instance, the GPT-2 vocabulary uses a specific token ID for the 'end of text' token, which signifies the end of a document or sentence [Video 34, 10:16–12:05].

To handle varying lengths, we will pad sequences with a special padding token or truncate them to a maximum length [Video 34, 11:44–13:31]. This ensures that all sequences within a batch have a consistent length, for example, 120 tokens [Video 34, 04:24–06:13].

We will implement a custom PyTorch `Dataset` class to manage this process [Video 34, 13:13–15:00]. This class will handle loading the data, performing tokenization, and applying padding or truncation [v34_c011, v34_c012, v34_c013, v34_c014]. The `__init__` method will initialize the dataset with the file path, tokenizer, maximum sequence length, and padding token ID [Video 34, 14:41–16:28]. The `__len__` method will return the total number of samples in the dataset [Video 34, 16:09–17:55]. The `__getitem__` method will be responsible for retrieving a single data sample, tokenizing the text, padding or truncating it to the `max_len`, and returning the encoded input tensor and the corresponding label tensor [v34_c013, v34_c014].

Once the `Dataset` is defined, we can instantiate a `DataLoader` [Video 34, 13:13–15:00]. The `DataLoader` will then be used to iterate over the dataset in batches [Video 34, 13:13–15:00]. We will create separate `DataLoader` instances for the training, validation, and testing datasets [Video 34, 29:21–30:59]. When creating a `DataLoader`, we specify parameters such as the batch size and the number of worker processes for parallel loading [Video 34, 22:01–23:51].

Iterating through a `DataLoader` yields batches of data [Video 34, 23:29–25:16]. Each batch will typically have two dimensions: the batch size and the sequence length [v34_c017, v34_c018]. For example, an input batch might have dimensions `[batch_size, sequence_length]`, and a target batch would have similar dimensions [Video 34, 23:29–25:16].

We can calculate the total number of batches in a dataset by dividing the total number of samples by the batch size [Video 34, 26:25–28:12]. This helps in understanding the training or evaluation process duration.

Finally, the `Dataset` class prepares input and target pairs [Video 34, 29:21–30:59]. In one scenario, the target pair is a token ID representation shifted from the input by one token to the right [Video 34, 29:21–30:59]. In another scenario, the target pair might consist of zeros and ones, corresponding to the classification labels [Video 34, 29:21–30:59]. Data loaders are then created for the training, validation, and testing datasets [Video 34, 29:21–30:59].

---

# Chapter 35: Coding the Model Architecture for LLM Classification Fine-Tuning


> *[Editorial: Continuing from "Data Loaders for Classification Fine-tuning"]*

In this chapter, we explore adapting a pre-trained LLM for classification tasks. Building on the previous chapters where we discussed LLM architecture and pre-training, we will cover: initializing a model with pre-trained weights, modifying the architecture for classification, and implementing a fine-tuning strategy.

Fine-tuning is essential for adapting a pre-trained model to a specific task [Video 35, 00:00–01:48]. This lecture focuses on classification fine-tuning, specifically for identifying spam messages [Video 35, 00:00–01:48]. The overall steps for this LLM classification project include downloading and pre-processing the dataset, creating data loaders, initializing the large language model, loading pre-trained weights, modifying the model architecture for fine-tuning, and implementing evaluation utilities [Video 35, 04:25–06:13]. We have already covered downloading the dataset, pre-processing it, and creating data loaders in previous lectures [Video 35, 00:00–01:48].

The dataset used is the SMS spam collection from the UCI Machine Learning repository, containing labels for 'ham' (not spam) and 'spam' [Video 35, 01:30–03:17]. Initially, the dataset was imbalanced, with 4825 'ham' messages and only 747 'spam' messages [Video 35, 01:30–03:17]. To address this, the dataset was balanced so that both categories have an equal number of data counts [Video 35, 01:30–03:17]. Data loaders were created to feed input in batches and convert the dataset into input and target pairs [Video 35, 01:30–03:17]. Sentences were broken down into tokens and converted into token IDs using a byte-pair encoder [Video 35, 01:30–03:17]. Short sentences were padded with token ID 50256, representing the end of text [Video 35, 02:56–04:45]. The data was split into 70% for training, 10% for validation, and 20% for testing [Video 35, 02:56–04:45]. The output tensor from the data loaders contains zeros for 'ham' and ones for 'spam' [Video 35, 02:56–04:45].

Instead of pre-training a model from scratch, which requires significant computational resources, we will load pre-trained GPT-2 weights into our model architecture [v35_c004, v35_c005]. OpenAI has made GPT-2 weights freely available for various parameter counts [Video 35, 05:52–07:41]. The process involves downloading these weights and model details provided by OpenAI and then loading these parameters into the model [Video 35, 05:52–07:41]. The base configuration for GPT-2 includes a vocabulary size of 50257, a context length of 1024, a dropout rate of 0, and a query-key-value bias term set to True, which are retained when loading pre-trained weights [v35_c006, v35_c007]. If text messages exceed the context length, tokens beyond this limit are removed [Video 35, 08:49–10:36]. The parameters dictionary, obtained after downloading GPT-2 parameters, contains keys for token embeddings, positional embeddings, parameters for each Transformer block, and the final normalization layer's scale and shift parameters [v35_c007, v35_c008].

To adapt a pre-trained LLM for classification, the original output layer, which predicts the next token, is replaced with a smaller output layer [v35_c012, v35_c013]. This new layer maps to the number of classes required for the classification task, such as two classes for spam/not spam [v35_c013, v35_c017, v35_c018]. This modification is referred to as adding a 'classification head' [v35_c013, v35_c014, v35_c019, v35_c020].

When fine-tuning, it's not always necessary to update all layers [v35_c014, v35_c015]. Lower layers, like token and positional embeddings, capture fundamental language structures applicable across tasks [Video 35, 20:33–22:21]. A strategy is to fine-tune only the classification head, the final Transformer block, and the final layer normalization module, while freezing the rest of the parameters [v35_c014, v35_c016, v35_c019, v35_c020]. This approach balances accuracy with computational cost [Video 35, 22:00–23:48]. For classification tasks, the output from the last token is used because it incorporates attention scores from all previous tokens, thus containing the maximum information from the sentence [v35_c016, v35_c017].

To fine-tune specific parts of a pre-trained model, other parameters are frozen by setting their 'requires_grad' attribute to False, preventing updates during training [v35_c019, v35_c020]. The new layers, like the classification head, will have 'requires_grad' set to True by default, making them trainable [v35_c019, v35_c020]. The final layer normalization connects the output of the Transformer block to the final output head [Video 35, 29:22–31:09].

---

# Chapter 36: Implementing the Training Loop for Spam Classification


> *[Editorial: Continuing from "Coding the Model Architecture for LLM Classification Fine-Tuning"]*

In this chapter, we explore the implementation of the training loop for a fine-tuned LLM used for spam classification. Building on the previous chapters where we prepared the data and modified the model architecture, we will cover calculating classification loss and accuracy, implementing the backward pass for parameter updates, and completing the fine-tuning project.

We begin by revisiting the SMS Spam Collection Dataset, which contains text messages labeled as either spam or not spam [Video 36, 00:00–01:48]. This dataset was downloaded from the UCL machine learning repository [Video 36, 00:00–01:48]. Initially, the dataset was imbalanced, with approximately 4,800 'no spam' messages and only 747 'spam' messages [Video 36, 00:00–01:48]. To address this, the data was balanced such that both the 'no spam' and 'spam' categories contained 747 messages each [v36_c001, v36_c002].

Following data balancing, data loaders were implemented to batch the dataset into inputs and targets [v36_c001, v36_c002]. The data was split into training (70%), testing (20%), and validation (10%) sets [Video 36, 01:31–03:18]. For the training data, the data loader creates batches, with each batch containing eight samples [Video 36, 01:31–03:18]. The input tensors have a column count equal to the number of token IDs corresponding to each text message, which is 120 in this case [Video 36, 01:31–03:18]. To ensure all text messages have a consistent number of token IDs, shorter messages were padded using token ID 50256, representing the end of text token [Video 36, 01:31–03:18]. The target tensors contain binary labels: 0 for 'no spam' and 1 for 'spam' [Video 36, 01:31–03:18]. The data loaders for validation and testing data also produce similarly batched data, resulting in 130 training batches, 19 validation batches, and 38 test batches [Video 36, 01:31–03:18].

The model architecture was adapted for classification by replacing its original final output layer, which was sized for the vocabulary, with a classification head [Video 36, 02:56–04:43]. This new head takes an input of size 768 (the embedding dimension) and outputs two values, representing the probabilities for 'spam' or 'no spam' for each token [Video 36, 02:56–04:43]. When an input text message is processed, the model generates an output for each token, with each output consisting of two values [v36_c003, v36_c004]. For classification, we focus on the output corresponding to the last token in the sequence, as it incorporates information from all preceding tokens through attention weights [Video 36, 04:25–06:13]. This final output for the last token provides two values, which are the raw outputs for the two classes [Video 36, 04:25–06:13].

To convert these raw outputs into class label predictions, a softmax function can be applied to obtain probabilities for each class [Video 36, 05:53–07:40]. The class with the highest probability is then selected as the predicted label [Video 36, 05:53–07:40]. For instance, if the outputs are [0.99, 0.01], index 0 (no spam) is predicted; if the outputs are [0.01, 0.99], index 1 (spam) is predicted [v36_c005, v36_c006]. Alternatively, the `argmax` function can be directly applied to the raw outputs to determine the predicted class label [Video 36, 07:20–09:08].

Classification accuracy is calculated by comparing the model's predictions with the actual target labels across the dataset [v36_c007, v36_c008]. This involves iterating through batches, obtaining predictions using `argmax` on the model's outputs, and then calculating the ratio of correctly predicted samples to the total number of samples [v36_c008, v36_c009, v36_c010].

The loss function quantifies the error between true and predicted values [Video 36, 14:40–16:27]. For classification tasks, categorical cross-entropy loss is commonly used [v36_c011, v36_c012]. This loss is calculated as the negative sum over all class labels of the true value (Yi) multiplied by the logarithm of the predicted probability (Pi) [Video 36, 16:11–18:00]. PyTorch's `torch.nn.functional.cross_entropy` function can be used for this calculation [v36_c013, v36_c014]. The model's output, which are the logits, are passed directly to this function, and it internally applies the softmax and computes the loss [v36_c014, v36_c015].

Backpropagation is the process of calculating the gradient of the loss function with respect to the model's trainable weights [v36_c015, v36_c016]. This gradient is then used by an optimization algorithm, such as AdamW, to update the weights and minimize the loss [v36_c019, v36_c022]. AdamW is a modification of the Adam Optimizer that includes weight decay [Video 36, 30:48–32:35].

The training loop orchestrates this process over multiple epochs, where one epoch represents a full pass through the entire dataset [Video 36, 23:29–25:16]. Within each epoch, the model iterates through batches of training data, performs a forward pass to get predictions, calculates the loss, and then performs a backward pass to compute gradients [v36_c018, v36_c019]. The optimizer then updates the model's parameters based on these gradients [Video 36, 26:25–28:12]. Periodically, the model's performance is evaluated on a validation set to monitor progress and detect overfitting [v36_c020, v36_c021]. The evaluation frequency determines how often the training and validation loss are printed, specified by the number of batches completed [Video 36, 29:22–31:08]. The evaluation iteration defines the number of batches used for each evaluation [Video 36, 29:22–31:08].

Finally, after training, the model is evaluated on a separate test set, which it has not encountered during training, to provide an unbiased estimate of its generalization performance [Video 36, 27:53–29:41]. This entire process constitutes the fine-tuning of the LLM for the specific task of spam classification [v33]. Instruction fine-tuning, a major category of fine-tuning, is used when building chatbots that respond to specific instructions [Video 36, 48:24–49:34].

---

# Chapter 37: Introduction to LLM Instruction Fine-tuning


> *[Editorial: Continuing from "Implementing the Training Loop for Spam Classification"]*

In this chapter, we explore instruction fine-tuning for LLMs. Building on our previous work with pre-training and classification-based fine-tuning, we will cover: the motivation behind instruction fine-tuning, its applications in real-world scenarios, different prompt styles, and the process of formatting instruction datasets.

In the initial lectures, we covered data preparation, the attention mechanism, and the LLM architecture [Video 37, 00:00–01:48]. Stage two involved the pre-training process, including the pre-training loop, model evaluation, and loading pre-trained weights from models like GPT-2 to construct a foundation model, also known as a pre-trained model [Video 37, 00:00–01:48]. We then began exploring fine-tuning, specifically classification-based fine-tuning, where a pre-trained model was fine-tuned to classify emails as spam or not spam [Video 37, 00:00–01:48]. Now, we will delve into a more common category of fine-tuning: instruction-based fine-tuning [Video 37, 00:00–01:48].

Pre-trained large language models are proficient at text completion but struggle with following instructions [Video 37, 01:28–03:16]. Without fine-tuning, an LLM can generate new tokens and sentences but cannot adhere to specific commands [Video 37, 01:28–03:16]. For instance, a pre-trained model cannot reliably correct grammar, convert text from active to passive voice, or adjust the tone of a sentence to be professional [Video 37, 01:28–03:16]. To build a personal assistant or any application requiring the LLM to understand and execute commands, fine-tuning is essential [Video 37, 01:28–03:16].

Instruction fine-tuning is crucial for enabling LLMs to follow instructions and to train them on domain-specific data [Video 37, 05:52–07:40]. This approach is also termed supervised instruction fine-tuning because it involves providing a set of instructions along with the expected responses [Video 37, 07:20–09:07].

Consider an e-commerce company aiming to build a customer support chatbot, like one for Amazon or Walmart [Video 37, 02:57–04:44]. Such a chatbot would assist users with order status, returns, and product recommendations [Video 37, 02:57–04:44]. A base pre-trained model might lack knowledge of the company's specific policies and products, making it difficult to answer user queries accurately [v37_c003, v37_c004]. Instruction fine-tuning allows companies to provide domain-specific instructions, such as guiding the chatbot to explain the return policy or refund process [Video 37, 04:26–06:12]. This ensures the chatbot understands general language and provides company-specific, accurate, and relevant responses [Video 37, 04:26–06:12].

Another example is a personalized healthcare assistant designed to help patients schedule appointments and manage medications [Video 37, 04:26–06:12]. While a pre-trained model may possess general healthcare knowledge, it lacks specifics about particular healthcare provider practices, treatment plans, and patient histories [Video 37, 04:26–06:12]. Fine-tuning with specific instructions related to these areas is vital for the assistant to understand medical terminology, follow healthcare guidelines, and personalize responses [Video 37, 05:52–07:40]. For instance, when a patient asks about diabetes management, the assistant can be fine-tuned to offer personalized advice based on specific medical guidelines [Video 37, 05:52–07:40].

We can fine-tune LLMs with various types of instructions, such as unit conversions (e.g., "convert 45 km to meters" with the answer "45,000 M") or vocabulary tasks (e.g., "provide a synonym for bright" with the answer "radiant") [Video 37, 05:52–07:40]. Another instruction type involves sentence editing, like removing passive voice from a given sentence [Video 37, 05:52–07:40].

To format instruction data, we need to provide the instruction, any relevant input, and the desired output for each example [Video 37, 10:18–12:04]. A common format is the Alpaca prompt style, developed by Stanford [Video 37, 13:13–15:02]. This style uses a specific prompt structure that includes a general instruction text, followed by the specific instruction and input [v37_c010, v37_c008]. The `format_input` function demonstrates how to construct this prompt, including a base instruction text and then incorporating the specific instruction and input from the data entry [v37_c008, v37_c010]. It also handles cases where the input field might be missing using `.get()` [Video 37, 10:18–12:04].

Another prompt style is the "53" format, developed by Microsoft [Video 37, 16:08–17:57]. In this style, the prompt uses "user" and "assistant" roles, where the user directly receives the instruction (e.g., "identify the correct spelling of the following word occasion"), and the assistant directly provides the output (e.g., "occasion") [Video 37, 16:08–17:57].

For training, the dataset will be split into training, testing, and validation sets, with 85% allocated for training, 10% for testing, and 5% for validation [Video 37, 22:01–23:48].

---

# Chapter 38: Data Batching for Instruction Fine-tuning


> *[Editorial: Continuing from "Introduction to LLM Instruction Fine-tuning"]*

In this chapter, we explore the process of organizing data into training batches for instruction fine-tuning. Building on the concepts of pre-training and fine-tuning from previous chapters, we will cover:

*   Recapping instruction fine-tuning and data formatting.
*   Understanding the process of batching data.
*   Tokenizing data and handling sequence lengths.
*   Constructing target token IDs for training.
*   Implementing data batching in code.

Instruction fine-tuning is a crucial process that involves providing a large language model (LLM) with a dataset consisting of instruction and desired response pairs [Video 38, 00:00–01:47]. This process aims to improve the LLM's ability to follow specific instructions, which pre-trained LLMs often struggle with [Video 38, 00:00–01:47]. The dataset used contains instruction and output pairs, where some pairs include an input, while others have the instruction and the response directly [Video 38, 00:00–01:47]. For example, an instruction might be to translate a sentence into French, with the sentence provided as input, or to convert a sentence to active voice, with the sentence embedded within the instruction itself [Video 38, 00:00–01:47].

Before feeding the data to the LLM for fine-tuning, it must be converted into a specific format known as the Alpaca prompt style [Video 38, 01:28–03:15]. This style involves constructing a prompt that includes the instruction, input (if provided), and the desired response [v38_c002, v38_c003]. The data is then partitioned into training, testing, and validation sets, typically with 85% for training, 10% for testing, and 5% for validation [v38_c003, v38_c004].

The next step, and the focus of this chapter, is batching the dataset [Video 38, 04:25–06:11]. Batching involves converting multiple data samples into a single batch, where each sample is represented numerically [v38_c005, v38_c006]. The primary goal of batching is to ensure that all samples within a batch have a consistent number of columns, meaning they have the same length in their numerical representation [Video 38, 10:17–12:03].

The first stage in converting data into a numerical representation is tokenization [Video 38, 08:49–10:37]. A tokenizer, such as the Byte Pair Encoder used by OpenAI, takes a sentence and converts it into a sequence of token IDs [v38_c007, v38_c008]. To ensure all sequences in a batch have the same length, padding tokens are added to shorter sequences [Video 38, 14:41–16:28]. These padding tokens extend the sequence up to the length of the longest sequence in the batch [v38_c008, v38_c009]. For models like GPT-2, the vocabulary size is 50257, and the token ID 50256 represents the end-of-text token, which signifies the end of a text sample [v38_c009, v38_c010]. The end-of-text token is crucial as it conveys that one text sample has ended and a new one is about to begin [Video 38, 13:13–15:00].

For the fine-tuning process, we need to construct target token IDs [Video 38, 14:41–16:28]. These are created by shifting the input token IDs to the right by one position, effectively dropping the first token and appending a padding token [Video 38, 14:41–16:28]. This rightward shift is performed because the model is engaged in a next token prediction task [v38_c012, v38_c013]. This approach is similar to the pre-training process, where the model also learns to predict the next token, enabling it to learn how to use instructions and inputs to generate responses [Video 38, 19:06–20:51].

To optimize the loss calculation, padding tokens in the target IDs are often replaced with a special value, typically -100 [Video 38, 20:34–22:19]. This is because -100 is the default 'ignore index' for PyTorch's cross-entropy loss function [Video 38, 44:01–45:46]. By using this ignore index, the padding tokens are excluded from the loss calculation, making the training process more efficient [v38_c015, v38_c016]. This masking of target token IDs corresponding to the instructions ensures that the model focuses on learning to predict the response tokens [Video 38, 46:57–48:44]. The construction of target token IDs involves shifting the input to the right by one, omitting the first entry, and then adding a padding token [Video 38, 14:41–16:28]. This process is fundamental to the next prediction task [Video 38, 16:09–17:58].

---

# Chapter 39: Data Loaders in Instruction Fine-Tuning


> *[Editorial: Continuing from "Data Batching for Instruction Fine-tuning"]*

In this chapter, we explore the creation and functionality of data loaders for instruction fine-tuning. Building on the previous steps of dataset download, formatting, and batching, we will cover: the role of data loaders in efficient batch access, the process of creating input-target pairs for next token prediction, handling padding and the ignore index, and integrating device transfer within data loaders.

Data loaders provide an efficient and sequential way to access batches of data, simplifying the LLM training process [Video 39, 00:00–01:47]. Using data loaders makes the process of training a large language model very easy because batches can be accessed in a sequential and much more efficient manner [Video 39, 00:00–01:47]. The PyTorch documentation describes data loaders as wrapping an iterable around a dataset, allowing iterative access to data samples [Video 39, 00:00–01:47]. The primary reason for using data sets and data loaders is the efficiency of data access, which significantly impacts the training of large models like LLMs with over 100 million parameters [Video 39, 00:00–01:47].

Instruction fine-tuning aims to teach a pre-trained LLM to follow instructions better by training it on a dataset of instruction-input-output pairs [Video 39, 01:28–03:16]. The process involves formatting data using a prompt template, such as the Alpaca format, which converts instructions, inputs, and outputs into prompts for the LLM [v39_c002, v39_c004]. The Alpaca format is a specific template used to convert instruction, input, and output into prompts for LLMs [Video 39, 01:28–03:16]. When training the LLM, this formatted prompt serves as the input, and the LLM is trained on a next token prediction task [Video 39, 02:56–04:45]. This means that within the prompt itself, input and target pairs are created [Video 39, 02:56–04:45]. The goal is for the LLM to learn to segregate instructions and inputs from the response it needs to predict [Video 39, 05:53–07:40].

Data batching involves several components: formatting data using a prompt template (like Alpaca), tokenizing the formatted data, adjusting token lengths within a batch (padding), creating target pairs by shifting inputs, and replacing padding tokens with -100 [v39_c004, v39_c005, v39_c006]. After tokenizing the data, sequences within a batch must have the same length [Video 39, 05:53–07:40]. This is achieved by padding shorter sequences with an end-of-text token (ID 50256) up to the length of the longest sequence in the batch [Video 39, 05:53–07:40]. For loss calculation, these padding tokens are replaced with -100, which acts as an 'ignore index' in PyTorch's categorical cross-entropy loss [Video 39, 08:48–10:35]. The ignore index (-100) means that tokens associated with these IDs will not be counted when calculating the loss function [Video 39, 08:48–10:35].

Data loaders wrap an iterable around a dataset, allowing sequential and efficient access to batches, which is crucial for training large models and simplifies accessing input-target pairs [v39_c001, v39_c007, v39_c013]. A batch from a data loader typically has a shape like [batch_size, sequence_length], for instance, 8x61 indicates a batch of 8 samples, each with 61 tokens [v39_c013, v39_c014, v39_c015]. The sequence length can vary between batches as it's determined by the longest sequence within that specific batch [v39_c014, v39_c015, v39_c016].

Transferring input and target tensors to a specific device (CPU, CUDA, MPS) can be integrated into the custom collate function of data loaders [Video 39, 11:45–13:32]. This allows device transfer to happen as a background process, preventing the GPU from being blocked during model training [v39_c009, v39_c010]. The device to be used for computation can be defined by prioritizing CUDA if available, otherwise falling back to CPU, as shown in the code `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` [Video 39, 13:13–15:00]. Furthermore, the `partial` function from Python's functional tools can be used to create a new version of a function with pre-filled arguments, such as `partial_colate_fn = partial(custom_colate_function, device=device, allowed_maximum_length=1024)` [Video 39, 14:40–16:27]. This allows specifying parameters like the device and allowed maximum length for the collate function [Video 39, 14:40–16:27].

The dataset is typically split into training, testing, and validation sets, with a common split being 85% for training, 10% for testing, and 5% for validation [v39_c012, v39_c013]. The maximum number of tokens considered at one time is referred to as the context length [Video 39, 14:40–16:27].

---

# Chapter 40: Instruction Fine-tuning: Loading Pre-trained LLM Weights


> *[Editorial: Continuing from "Data Loaders in Instruction Fine-Tuning"]*

In this chapter, we explore the process of loading pre-trained LLM weights for instruction fine-tuning. Building on the previous stages of data preparation, we will cover:

*   Understanding instruction fine-tuning
*   The concept of loading pre-trained weights
*   Benefits of reusing pre-trained weights
*   Exploring GPT-2 model configurations
*   Implementing the weight loading process

Instruction fine-tuning refers to training a pre-trained LLM with a specific dataset to teach it to correctly follow instructions [Video 40, 00:00–01:48]. In the pre-training phase, parameters are trained on a vast amount of data, bringing the model to a knowledgeable state [v40_c002, v40_c004]. Loading a pre-trained LLM involves initializing the trainable weights of an LLM architecture with values obtained from a pre-trained model, rather than starting from random initialization [v40_c001, v40_c002, v40_c003, v40_c004, v40_c008].

Within an LLM architecture, trainable weights are parameters that are adjusted during training [Video 40, 01:29–03:16]. These include weights in multi-head attention (query, key, value matrices), feedforward neural networks, layer normalization (scale and shift parameters), and token and positional embedding layers [Video 40, 01:29–03:16]. When OpenAI released GPT-2 weights, they provided them for multiple models with varying parameter sizes: 124 million, 155.8 million, 345 million, and 774 million [v40_c002, v40_c003, v40_c005]. These correspond to different folders from which weights can be downloaded [Video 40, 01:29–03:16].

Reusing pre-trained weights offers significant advantages because a substantial amount of information is already captured correctly, such as the semantic meaning in token embeddings [Video 40, 02:56–04:37]. Training a large neural network from scratch would require a very long time and considerable computational resources [Video 40, 02:56–04:37]. By reusing pre-trained weights, the model begins from a much more knowledgeable state instead of random initialization, which significantly reduces the computational time and resources needed for training or fine-tuning [v40_c003, v40_c004]. The fine-tuning process always occurs after pre-training, where the model is brought to a knowledgeable state before being trained on a specific dataset to further improve its weights and parameters [Video 40, 04:29–06:11].

For this instruction fine-tuning task, we will use the GPT-2 medium model, which has 355 million parameters [Video 40, 05:53–07:39]. This specific configuration has a context size of 1024, 24 Transformer blocks, and 16 attention heads per block [v40_c005, v40_c007, v40_c011]. The weights for this model require approximately 1.42 GB of space, so ensure you have sufficient storage on your local machine [Video 40, 05:53–07:39]. The base configuration includes a vocabulary size of 50257 and a context length of 1024 [Video 40, 07:20–09:08]. We set the dropout rate to zero and the query, key, value bias to true, which means bias terms will be initialized along with the weight matrices [v40_c005, v40_c006].

To load these weights, we first import the `download_and_load_gpt2` function, which downloads and pre-processes the GPT-2 parameters from seven files into a `params` dictionary [v40_c007, v40_c008]. This dictionary organizes weights for Transformer blocks, token embeddings, positional embeddings, and the final normalization layer, making them easily accessible [Video 40, 10:17–12:05]. The `params` dictionary is then used in conjunction with the `load_weights_into_GPT` function to map these downloaded parameters into the constructed GPT model architecture, assigning the pre-trained values to the corresponding trainable parameters [v40_c008, v40_c009].

Users can select different GPT-2 model sizes based on their hardware capabilities; for instance, GPT-2 small (124 million parameters) is suitable for lower-spec machines, while larger models are recommended for systems with GPU access [Video 40, 11:45–13:31]. Before proceeding with fine-tuning, the performance of the pre-trained LLM can be evaluated on validation tasks by comparing its output to the expected response [v40_c009, v40_c010]. This evaluation helps gauge how far the model is from the desired outcome, even without specific training on the task [Video 40, 13:12–14:59]. The `generate` function, when called, uses the model and trained weights to generate new tokens, with the maximum number of new tokens to generate as a parameter [Video 40, 14:41–16:28].

---

# Chapter 41: LLM Fine-tuning Training Loop


> *[Editorial: Continuing from "Instruction Fine-tuning: Loading Pre-trained LLM Weights"]*

In this chapter, we explore the process of fine-tuning a pre-trained LLM to follow instructions. Building on the pre-trained LLM architecture developed in previous chapters, we will cover:

*   The three stages of LLM fine-tuning.
*   The training loop and loss function for instruction fine-tuning.
*   The role of hyperparameters and evaluation during fine-tuning.

We begin by employing instruction fine-tuning to enhance an LLM's ability to follow instructions [Video 41, 00:00–01:50]. This process follows three stages: preparing the dataset, fine-tuning the LLM, and evaluating the LLM [Video 41, 00:00–01:50].

Stage one involved preparing the dataset by downloading and formatting it using a specific prompt format, such as the Alpaca format [Video 41, 00:00–01:50]. We then divided this dataset into multiple batches and created training, testing, and validation data loaders [Video 41, 00:00–01:50].

Stage two is the fine-tuning of the LLM itself [Video 41, 00:00–01:50]. In the previous lecture, we took a pre-trained LLM architecture and loaded it with pre-trained weights, for example, from the GPT-2 355 million parameter model [Video 41, 00:00–01:50]. This instruction dataset consists of 1100 instruction input-output pairs [Video 41, 01:29–03:15]. The goal is that by training the LLM's weights again using this instruction data, it will become much better at responding to instructions [Video 41, 01:29–03:15]. Previously, when given an instruction to convert an active sentence to passive, the LLM simply regenerated the input and failed to perform the conversion [Video 41, 01:29–03:15].

Various components within the LLM architecture possess trainable parameters, including token embeddings, positional embeddings, layer normalization (scale and shift), multi-head attention (query, key, value matrices), feed-forward neural networks, and the final output layer [Video 41, 02:57–04:43]. We will train this architecture again on the instruction dataset so that the weights are optimized and the LLM can effectively answer instructions [Video 41, 02:57–04:43].

The reason for pre-training is that the model starts from a knowledgeable state rather than a random one [Video 41, 02:57–04:43]. Pre-training allows the model to understand semantic meaning, language structure, and the relationships between words [Video 41, 02:57–04:43]. This foundational knowledge is crucial before fine-tuning on a specific dataset [Video 41, 02:57–04:43]. Fine-tuning always follows the pre-training stage [Video 41, 04:25–06:11].

Before proceeding with fine-tuning, we need to understand the training loop and the loss function [Video 41, 04:25–06:11]. The training loop and loss function are identical to those used during pre-training [Video 41, 04:25–06:11]. The training loop iterates through each batch of the dataset, calculates loss gradients, resets gradients, performs a backward pass to compute gradients with respect to parameters, and updates parameters using an optimizer [v41_c004, v41_c007, v41_c008].

For next token prediction, the target is the input sequence shifted right by one token with an end-of-text token [Video 41, 05:52–07:40]. The loss is computed between this true target and the predicted value obtained from the generate function [Video 41, 05:52–07:40]. The loss function used is the cross-entropy loss [Video 41, 07:22–09:10]. Cross-entropy loss is essentially the negative logarithm of the probability; since probabilities are involved, we aim for the probability to be as close to one as possible to decrease the loss towards zero [Video 41, 07:22–09:10].

We will use a gradient descent-based optimizer, such as AdamW, which combines Adam with weight decay [v41_c008, v41_c009]. AdamW tracks gradients and squared gradients to prevent local minima and accelerate convergence, and it is predominantly used in machine learning [Video 41, 10:17–12:03]. The update step follows the principle: W_new = W_old - alpha * (partial derivative of loss with respect to W) [Video 41, 04:25–06:11]. This process is repeated many times, aiming to minimize the loss function [Video 41, 04:25–06:11].

Hyperparameters, such as learning rate and weight decay, can be changed, and doing so might yield better results [Video 41, 11:44–13:32]. Experimenting with these hyperparameters is encouraged for learning [Video 41, 11:44–13:32].

Evaluation frequency determines how often results are displayed, while evaluation iterations specify after how many iterations the loss is calculated on the evaluation dataset [Video 41, 13:13–15:02]. Setting both to the same value means evaluation and display occur after that many batches [Video 41, 13:13–15:02]. A starting context is provided to evaluate generated responses during training [v41_c010, v41_c011]. This context is typically an example from the validation set to monitor the model's progress on a known task [Video 41, 14:41–16:30].

Training LLMs can be time-consuming, especially on basic hardware like a CPU with limited RAM [Video 41, 16:09–17:56].

---

# Chapter 42: Evaluating Fine-Tuned LLMs


> *[Editorial: Continuing from "LLM Fine-tuning Training Loop"]*

In this chapter, we explore the crucial stage of evaluating fine-tuned LLMs. Building on the fine-tuning process completed in the previous chapter, we will cover:

*   The stages of an instruction fine-tuning project.
*   Challenges in LLM evaluation.
*   Methods for evaluating instruction fine-tuned LLMs.
*   Practical implementation of response extraction.
*   Using Ollama for local LLM inference.

The instruction fine-tuning project is divided into distinct stages [Video 42, 00:00–01:50]. Stage one involved the preparation of the dataset, including downloading, batching, and creating data loaders [Video 42, 00:00–01:50]. Stage two focused on loading a pre-trained LLM and then fine-tuning it on the instruction input-output dataset [Video 42, 01:28–03:16]. The current stage, stage three, is dedicated to evaluating the large language models [Video 42, 02:57–04:45].

The instruction dataset used consists of instruction input and output pairs, aiming to train the LLM to be better at responding to instructions [Video 42, 00:00–01:50]. This dataset was split with 85% allocated for training, 10% for testing, and 5% for validation [Video 42, 01:28–03:16]. For fine-tuning, a GPT-2 model with 355 million weights was loaded as a foundational base [v42_c002, v42_c003].

Due to compute limitations, the model was initially trained for only one epoch [Video 42, 01:28–03:16]. However, it was noted that increasing the epochs to two or more can significantly improve the quality of the LLM's output [v42_c002, v42_c003, v42_c008]. Even with one epoch, the fine-tuned LLM showed improvement compared to its pre-fine-tuning state [Video 42, 02:57–04:45]. For instance, when asked to convert an active sentence to passive, the fine-tuned model responded with "The meal is prepared by the chef every day," which is an improvement over random answers, though not the exact ground truth of "The meal is cooked by the chef every day" [v42_c003, v42_c004].

Evaluating LLMs presents a significant challenge because it's not as straightforward as binary classification [Video 42, 04:25–06:11]. We need to compare sentences and establish a scoring system to determine performance [v42_c004, v42_c005]. The evaluation of LLMs itself consists of three stages: extracting responses, qualitative evaluation, and scoring the responses [Video 42, 05:52–07:39].

The first step in evaluation is to extract and save the responses generated by the fine-tuned LLM for every input in the test dataset [v42_c005, v42_c006]. This involves collecting these responses for manual analysis [Video 42, 05:52–07:39].

Researchers have developed common methods for evaluating instruction fine-tuned LLMs [Video 42, 11:44–13:32]. These include general knowledge tests and benchmarking, qualitative evaluation, and scoring responses [Video 42, 11:44–13:32]. A prominent benchmark is MMLU, which stands for Measuring Massive Multitask Language Understanding [v42_c009, v42_c010]. MMLU is designed to evaluate a text model's ability to learn and apply knowledge across various domains [Video 42, 14:40–16:28]. It consists of 57 tasks covering humanities, social sciences, and other areas, ranging from elementary to professional levels [Video 42, 14:40–16:28].

Other LLM evaluation methods include human preference comparison, where humans compare the performance of multiple LLMs [Video 42, 14:40–16:28]. A third method involves automatically evaluating responses using another LLM, which allows for efficient assessment without extensive human involvement [Video 42, 16:10–17:57].

To implement the extraction of responses, we can use a function that queries the model [Video 42, 32:18–34:03]. Tools like Ollama allow you to run LLMs on your laptop [Video 42, 29:23–31:08]. Using Ollama, you can load a model and then use a `query_model` function to pass prompts and receive responses [v42_c021, v42_c023]. This function helps in passing a prompt to the LLM through Ollama and obtaining its responses [Video 42, 32:18–34:03]. When using the model in this manner, it is in inference mode, not pre-training mode [Video 42, 24:56–26:45].

For saving the extracted responses, a JSON file named `response.json` can be utilized to store the input, the ground truth answer, and the LLM's generated response [Video 42, 51:20–52:58]. This structured data facilitates subsequent analysis and scoring [Video 42, 51:20–52:58].

It's important to distinguish between different fine-tuning techniques. Parameter-efficient fine-tuning (PEFT) is a method where the fine-tuning process is made more efficient than normal fine-tuning [Video 42, 48:26–50:13]. The MMLU benchmark is also referred to as MLU in some contexts [Video 42, 49:53–51:39].

---

# Chapter 43: Recap: Building LLMs from Scratch


> *[Editorial: Continuing from "Evaluating Fine-Tuned LLMs"]*

In this chapter, we explore a summary of the LLM building process. Building on the foundational concepts covered in previous chapters, we will cover:

*   The overall philosophy and stages of building an LLM.
*   The data pre-processing pipeline.
*   The attention mechanism and its role.
*   The Transformer block and LLM architecture.
*   The pre-training and fine-tuning stages.
*   LLM training and evaluation.

The series focuses on understanding the fundamental workings of LLMs rather than just running applications [Video 43, 00:00–01:48]. The entire lecture series was built from scratch, with no assumptions made and all concepts covered in depth [Video 43, 01:28–03:17]. The process of building a large language model is divided into three stages [Video 43, 01:28–03:17]. Stage 1 involves data preparation and sampling, understanding the attention mechanism, and the LLM architecture [Video 43, 01:28–03:17]. Stage 2 is pre-training, including implementing the loss function, backward pass, and training millions or billions of parameters [Video 43, 02:56–04:44]. Stage 3 is fine-tuning for specific tasks [Video 43, 02:56–04:44]. Pre-training alone is not sufficient; fine-tuning is necessary for LLMs to perform well on specific tasks [Video 43, 02:56–04:44].

The first step in building an LLM is to implement the data pre-processing pipeline [Video 43, 02:56–04:44]. This pipeline converts input text into tokens, then token IDs [Video 43, 04:24–06:12]. After this, token IDs are converted into a higher dimensional vector space to capture semantic meaning, resulting in token embeddings [Video 43, 04:24–06:12]. The projections of token IDs into higher dimensional vector spaces are called token embeddings [Video 43, 04:24–06:12]. Positional embeddings are then added to these token embeddings to account for token position, which is important for predicting the next token [Video 43, 04:24–06:12]. When token embeddings are added to positional embeddings, the result is input embeddings [Video 43, 04:24–06:12]. The entire goal of the data pre-processing pipeline is to take input text from numerous documents and convert it into sentences, tokens, token IDs, token embeddings, and finally input embeddings [Video 43, 04:24–06:12]. For example, in GPT-2, the embedding dimension is 768 [Video 43, 05:53–07:41].

The attention mechanism is the driving engine that gives LLMs their power [Video 43, 05:53–07:41]. The main idea of attention is to understand the relationship of one token with all other tokens, not just its semantic meaning [Video 43, 05:53–07:41]. Attention determines how much importance should be given to other tokens [Video 43, 05:53–07:41]. At the end of the attention mechanism implementation, input vectors are converted into context vectors [Video 43, 05:53–07:41]. These context vectors are richer because they include information about how a token relates to all other tokens in the sentence [Video 43, 07:20–09:07]. Multiple attention heads are used to capture various and long-range dependencies within a large paragraph [Video 43, 07:20–09:07]. The context vector matrices from multiple attention heads are combined to form the final context vector matrix [Video 43, 07:20–09:07]. The Transformer block is the core component of the LLM architecture where the attention mechanism is implemented [Video 43, 08:48–10:34]. It includes a normalization layer, multi-head attention, dropout, shortcut connections, and a feedforward neural network [Video 43, 08:48–10:34]. The loged sensor is then used to predict the next token given an input sequence [Video 43, 10:17–12:04].

The LLM training loop involves calculating the loss on a batch, performing a backward pass to compute gradients with respect to all trainable weights, and then updating the weights using an optimizer [Video 43, 11:44–13:30]. This includes updating weights in token embeddings, positional embeddings, layer normalization, attention matrices, and feedforward networks [Video 43, 11:44–13:30]. A formula representing vanilla gradient descent for updating model weights is $w_{i+1} = w_i - \alpha * \frac{\partial loss}{\partial w}$ [Video 43, 13:14–15:00].

After pre-training, LLMs can be fine-tuned for specific tasks [Video 43, 14:42–16:28]. This includes classification fine-tuning, such as spam detection, and instruction fine-tuning, where the LLM is trained to follow instructions [Video 43, 14:42–16:28]. Two hands-on projects were completed: an LLM classifier for spam detection and a personal assistant that follows instructions [Video 43, 02:56–04:44].

LLM evaluation can be done using benchmarks like MMLU (Measuring Massive Multitask Language Understanding), human evaluation, or by using a powerful LLM to evaluate another LLM [Video 43, 16:09–17:55].