<!-- PAI-SG-LINKS:BEGIN -->
## Project Links

- [Project Portal](https://statera-library.github.io/#repo-01_vol_19_neural_networks_from_scratch)
- [Statera Library Portal](https://statera-library.github.io/)
<!-- PAI-SG-LINKS:END -->

# Volume 19 — Neural Networks from Scratch

> **Repository Status: Manuscript Upload in Progress**  
> The manuscript and technical materials for this repository are currently being prepared and uploaded. Please check back for updates.

## About This Volume

**Neural Networks from Scratch** teaches deep learning by constructing its machinery piece by piece. High-level libraries hide the operations that make training work, which is convenient until something fails. This volume uses NumPy to build a small but structured framework, giving readers direct control over parameters, gradients, layers, losses, and optimizers.

The chapters begin with a minimal framework and proceed through layers, forward and backward passes, optimization, training, and debugging. They then extend the design to convolutional, recurrent, and attention components, compare it with established frameworks, and apply it to complete projects. Testing, project structure, and checklists give the work the discipline expected of real software.

**Chapter 01 — Foundations and Minimal Framework.** This chapter explains why building a network by hand is worth the effort and sets up the core of a small framework. It reviews NumPy arrays, designs a computation graph, and introduces autograd concepts. A base module class and containers for parameters and gradients establish the structure used throughout the volume.

**Chapter 02 — Building Layers.** A consistent interface lets simple parts combine into larger models. This chapter implements linear layers with bias handling, ReLU, sigmoid, tanh, and softmax, followed by dropout, batch normalization, and layer normalization. A sequential container and guidance for custom layers show how independent components become a working network.

**Chapter 03 — Forward and Backward Pass.** This chapter develops the mechanism at the center of learning. It explains forward and backward passes, derives the chain rule, and works through backpropagation manually before coding it for linear layers and activations. Computation graph traversal, gradient accumulation, and gradient checking then turn the derivation into code that can be verified.

**Chapter 04 — Loss and Optimization.** Here the network receives an objective and a way to pursue it. Readers implement MSE, MAE, and cross-entropy, combine softmax with cross-entropy, and define custom losses. SGD, momentum, Nesterov, RMSProp, and Adam are written as optimizers, and learning rate schedulers show how step size can be controlled during training.

**Chapter 05 — Training Loop.** This chapter connects data, model, loss, and optimizer in one repeatable process. It builds batching, the forward, loss, backward, and update cycle, and a validation loop, then adds metrics tracking and logging. Checkpoint saving and loading, best model selection, and configuration-driven training make experiments easier to resume and compare.

**Chapter 06 — Debugging.** Neural network code can run without errors and still learn nothing. This chapter teaches readers to detect NaN and infinite values, recognize exploding or vanishing gradients, and investigate a loss that does not decrease. It examines initialization, data problems, leakage, overfitting, and underfitting, and uses visualizations of activations and gradients as evidence.

**Chapter 07 — Extending the Framework.** A useful design should accept new ideas without being rewritten. This chapter adds CNN layers, RNN layers, and an attention module to the minimal framework. Modular blocks, reusable components, and a configurable model builder show how sound interfaces allow the code to grow while remaining understandable.

**Chapter 08 — Framework Comparison.** With a working implementation in hand, readers can judge what established frameworks provide. This chapter compares NumPy, TensorFlow, PyTorch, and JAX in execution model, autograd, performance, debugging, and production readiness. It clarifies eager, graph, and JIT execution and gives each major framework its own discussion.

**Chapter 09 — End-to-End Projects.** Complete projects test whether the components work together. This chapter applies the framework to MNIST, a CIFAR-10 MLP, tabular classification and regression, and a custom dataset. An industrial case study extends the exercise to a more applied setting, where readers must connect implementation choices to a practical goal.

**Chapter 10 — Advanced Topics.** This chapter looks beneath and beyond the minimal framework. It builds a custom autograd engine and studies computation graph optimization, memory use, and vectorization. Mixed precision and multi-GPU concepts introduce the demands of larger workloads, and a final discussion considers what separates educational code from a production system.

**Chapter 11 — Testing and Validation.** Handwritten numerical code needs systematic proof of correctness. This chapter sets out a unit testing strategy and applies tests to layers, gradients, and complete models. Numerical stability and benchmark tests extend the approach, helping readers detect subtle regressions before they distort experimental results.

**Chapter 12 — Project Structure and Engineering.** This chapter turns a collection of scripts into a maintainable codebase. It covers code organization, modular design patterns, configuration management, and a logging and debugging framework. Reproducibility settings and documentation standards help other engineers run the project, understand its decisions, and extend it safely.

**Chapter 13 — Checklists and Best Practices.** The final chapter gathers the volume into practical checklists for implementation, layer design, backpropagation validation, training loops, and debugging. A framework migration checklist supports the move from handwritten code to established tools, so that lessons learned from scratch carry over into everyday engineering.

Across these topics, the central principle is that **implementation is a test of understanding**. Writing a gradient, checking it numerically, and tracing a failed run expose assumptions that a single library call can conceal. The aim is not to replace mature frameworks, but to use them with better judgment and to debug them with greater confidence.

For **Physical AI**, this knowledge is valuable where models must run within the limits of real machines. Understanding memory use, numerical precision, and computational cost helps engineers adapt networks to on-device hardware and investigate unexpected behavior. The **Physical AI Spider Grid (PAI-SG)** provides an architectural context for relating such models to edge devices, on-premise systems, and cloud infrastructure while keeping safety responsibilities explicit.

---

## Chapter Directory

- [Chapter 01 — Foundations and Minimal Framework](Chapter_01_Foundations_and_Minimal_Framework/)
- [Chapter 02 — Building Layers](Chapter_02_Building_Layers/)
- [Chapter 03 — Forward and Backward Pass](Chapter_03_Forward_and_Backward_Pass/)
- [Chapter 04 — Loss and Optimization](Chapter_04_Loss_and_Optimization/)
- [Chapter 05 — Training Loop](Chapter_05_Training_Loop/)
- [Chapter 06 — Debugging](Chapter_06_Debugging/)
- [Chapter 07 — Extending the Framework](Chapter_07_Extending_the_Framework/)
- [Chapter 08 — Framework Comparison](Chapter_08_Framework_Comparison/)
- [Chapter 09 — End-to-End Projects](Chapter_09_End_to_End_Projects/)
- [Chapter 10 — Advanced Topics](Chapter_10_Advanced_Topics/)
- [Chapter 11 — Testing and Validation](Chapter_11_Testing_and_Validation/)
- [Chapter 12 — Project Structure and Engineering](Chapter_12_Project_Structure_and_Engineering/)
- [Chapter 13 — Checklists and Best Practices](Chapter_13_Checklists_and_Best_Practices/)

---

# Statera Working Group — Physical AI Knowledge Initiative

## About This Working Group

The **Statera Working Group** is an open technical knowledge initiative supporting research, engineering education, and responsible collaboration across artificial intelligence, robotics, autonomous systems, and Physical AI. Its repositories organize manuscripts, conceptual architectures, and technical studies to make foundational ideas accessible and encourage reproducible discussion. Educational examples and proposed architectures should not be understood as certified products or validated deployments unless the necessary supporting evidence is provided.

---

## Physical AI Spider Grid (PAI-SG)

![Physical AI Spider Grid](assets/Spider_Grid.png)

The **Physical AI Spider Grid (PAI-SG)** describes a conceptual framework linking robot-local **Edge AI**, facility-level **On-Premise AI**, and distributed **Cloud AI** capabilities. Learning and evaluation workflows may span these layers, while immediate control, safety supervision, data governance, and operational responsibilities must remain clearly assigned. The framework is intended to support an integrated view of sensing, representations, learning, planning, deployment, and continuous improvement.

---

## Global Collaboration

Researchers, practitioners, universities, and industrial teams are welcome to contribute technical corrections, reproducible experiments, educational material, and thoughtful comparisons of learning methods. Contributions should respect data provenance, intellectual property, applicable licenses, privacy, and safety requirements. Public repositories should contain only material approved for release.

---

## Research, Contribution, and Donation

This repository supports open technical discussion and responsible knowledge sharing. Collaboration and voluntary support do not imply endorsement, certification, or verification of any reported result. Performance claims should include their evaluation protocol, data conditions, compute budget, and known limitations.

---

## Contact

**Richard Minsoo Go**  
Statera Working Group

**Research Contact:** [gominsoo888@gmail.com](mailto:gominsoo888@gmail.com)  
**LinkedIn:** [Richard Minsoo Go](https://www.linkedin.com/in/richard-minsoo-go-a014b3312/)

---

**Physical AI Spider Grid (PAI-SG)**  
*Connecting Physical Intelligence — From Edge to Collective Intelligence — For a Smarter Real World*

**Many Robots · One Intelligence · A Smarter Tomorrow**
