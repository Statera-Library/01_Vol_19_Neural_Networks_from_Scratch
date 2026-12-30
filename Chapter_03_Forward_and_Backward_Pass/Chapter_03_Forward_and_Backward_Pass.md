**Volume 19. Neural Networks from Scratch**


# 03. Forward and Backward Pass

## 03.00 Forward Pass Concept

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

The forward pass is the fundamental computational process through which a neural network transforms input data into predictions or meaningful representations. It begins when numerical inputs enter the network and proceeds through a sequence of mathematical operations until the final output is produced. Every neural network, regardless of its architectural complexity, depends on this mechanism to perform its primary computational function.

When building a neural network from scratch, the forward pass provides the first opportunity to connect mathematical theory with executable software. Rather than relying on predefined operations supplied by deep learning frameworks, developers explicitly implement matrix multiplication, bias addition, activation functions, and intermediate transformations. This approach reveals how individual computational components cooperate to produce network outputs.

A neural network can be understood as a composition of mathematical functions, where each layer receives an input, applies a transformation, and returns an output. The output of one layer becomes the input of the next layer in a sequential architecture. Through this repeated transformation, the network progressively converts raw numerical information into representations that are increasingly suitable for solving the target problem.

The simplest forward computation occurs within an artificial neuron. Each input value is multiplied by its corresponding weight, and the resulting products are summed together with a bias term. This weighted sum represents the linear response of the neuron before an activation function is applied. The weights determine the relative influence of input features, while the bias allows the response to shift independently of the input values.

In a fully connected layer, multiple neurons perform these operations simultaneously. Instead of calculating individual weighted sums through explicit iteration, the entire computation can be expressed as matrix multiplication followed by bias addition. This vectorized formulation simplifies implementation, improves computational efficiency, and establishes a consistent mathematical structure for processing multiple samples and neurons.

Consider an input matrix X containing B samples, each represented by D numerical features. A linear layer with H output neurons uses a weight matrix W with dimensions D by H and a bias vector b containing H elements. The forward transformation is expressed as Z = XW + b, producing an output matrix with dimensions B by H. Each row corresponds to a sample, while each column represents a neuron response.

Bias addition introduces the concept of broadcasting, which is particularly important when implementing neural networks using NumPy. Although the bias vector contains only H elements, it is added to every row of the output matrix. Broadcasting enables this operation without explicitly duplicating the bias vector for each sample, reducing unnecessary memory consumption while maintaining mathematical consistency across the entire batch.

Linear transformations alone cannot provide the expressive capabilities required by most neural networks. Regardless of the number of consecutive linear layers, their composition remains an affine transformation when biases are included. Activation functions overcome this limitation by introducing nonlinear behavior, allowing the network to represent complex relationships, nonlinear decision boundaries, and hierarchical feature interactions.

Common activation functions include the Rectified Linear Unit, sigmoid, and hyperbolic tangent. ReLU replaces negative values with zero while preserving positive values. Sigmoid maps numerical inputs into the interval between zero and one, whereas hyperbolic tangent produces outputs between negative one and positive one. Each function introduces different computational characteristics that influence representation learning and subsequent gradient propagation.

The distinction between pre-activation values and activation outputs is important in a from-scratch implementation. Pre-activation values represent the results of weighted summation and bias addition, while activation outputs represent the transformed values passed to subsequent layers. Maintaining this distinction allows developers to inspect intermediate computations and preserve the information required for calculating derivatives during the backward pass.

A multilayer perceptron extends the basic forward computation by connecting several linear and activation layers. The first layer receives the original input features, intermediate layers construct hidden representations, and the final layer produces task-specific outputs. Each transformation contributes to the overall mapping between input and output, with the network architecture determining how information flows through the computational system.

The meaning of the final output depends on the learning objective. A regression network may produce unrestricted numerical predictions, while a binary classification network may produce a single logit or a probability obtained through sigmoid activation. A multiclass classification network typically produces a vector of logits, which can be converted into a probability distribution using the softmax function when required.

Softmax transforms a collection of logits into nonnegative values whose sum equals one. Its computation involves exponentiating each logit and dividing the resulting value by the sum of all exponentiated logits within the same sample. A numerically stable implementation subtracts the maximum logit before exponentiation, preserving the mathematical result while reducing the possibility of numerical overflow.

From a software engineering perspective, the forward pass should be implemented through a consistent layer interface. Each layer exposes a forward operation that accepts an input array and returns an output array. This abstraction allows linear layers, activation functions, normalization layers, and other computational modules to be combined without requiring the surrounding network to understand their internal implementation details.

A sequential container provides a convenient mechanism for organizing multiple layers into a complete neural network. During forward execution, the container passes the input through each registered layer in the specified order. The result returned by the final layer becomes the network output. Such a design separates architectural composition from individual layer computations and supports reusable, maintainable framework development.

The forward pass can also be represented as the execution of a computation graph. In this representation, operations and numerical values are connected through dependency relationships that describe how outputs are derived from inputs. Each operation executes only after its required inputs become available. Sequential neural networks represent a simple case, while architectures containing branches and shared components require more general dependency management.

Intermediate values generated during forward execution are essential for training. A linear layer may preserve its input because the weight gradient depends on that input, while an activation layer may preserve its pre-activation values or outputs. These stored values form a computational cache that enables the backward pass to calculate local derivatives without unnecessarily repeating the entire forward computation.

The design of forward caches must balance computational convenience against memory efficiency. Storing every intermediate value simplifies derivative calculations but increases memory requirements as network depth and batch size grow. A minimal framework should preserve only the information required by subsequent backward operations and ensure that cached values correspond to the correct forward execution and parameter state.

Forward execution behaves differently during training and inference when certain layers are present. Dropout randomly suppresses selected activations during training, while inference disables this stochastic transformation. Batch normalization typically uses current batch statistics during training and accumulated running statistics during inference. A reliable framework must therefore provide explicit mechanisms for controlling execution modes throughout the network.

Numerical stability is another important consideration because floating-point arithmetic has limited precision and representable range. Large intermediate values can cause overflow, while extremely small values may become numerically insignificant or underflow to zero. Stable activation implementations, appropriate parameter initialization, and careful monitoring of intermediate outputs help maintain reliable computations across multiple layers.

Tensor shape management is equally fundamental to correct forward execution. Every layer must receive input dimensions compatible with its parameter configuration and return outputs consistent with subsequent layers. Incorrect matrix orientations, unintended broadcasting, or misplaced batch dimensions can produce execution errors or silently incorrect results. Explicit shape validation makes these problems easier to identify during framework development.

Testing the forward pass should begin with small, deterministic examples whose expected outputs can be calculated manually. Developers can assign known weights, biases, and input values to individual layers and compare the computed results against reference calculations. Once individual components are verified, multiple layers can be connected to confirm that information flows correctly through the complete network.

The forward pass establishes the computational foundation for loss evaluation, backward propagation, gradient accumulation, and parameter optimization. It determines what the network predicts, which intermediate representations are constructed, and what information becomes available for learning. By implementing this process explicitly, developers gain the understanding necessary to construct, validate, debug, and extend neural network frameworks from first principles.

순전파(Forward Pass)는 신경망(Neural Network)이 입력 데이터(Input Data)를 예측값(Prediction) 또는 의미 있는 표현(Representation)으로 변환하는 기본적인 계산 과정이다. 수치화된 입력이 신경망에 전달되면서 시작되며, 최종 출력(Output)이 생성될 때까지 일련의 수학적 연산을 수행한다. 모든 신경망은 아키텍처(Architecture)의 복잡성과 관계없이 주요 계산 기능을 수행하기 위해 이러한 메커니즘에 의존한다.

신경망을 처음부터 구현(From Scratch)할 때 순전파는 수학적 이론(Mathematical Theory)과 실행 가능한 소프트웨어(Executable Software)를 연결하는 첫 번째 기회를 제공한다. 개발자는 딥러닝 프레임워크(Deep Learning Framework)가 제공하는 사전 정의된 연산에 의존하는 대신 행렬 곱셈(Matrix Multiplication), 편향 덧셈(Bias Addition), 활성화 함수(Activation Function), 중간 변환(Intermediate Transformation)을 직접 구현한다. 이러한 접근 방식은 개별 계산 구성 요소가 어떻게 상호작용하여 신경망의 출력을 생성하는지 보여준다.

신경망은 수학적 함수의 합성(Composition of Mathematical Functions)으로 이해할 수 있으며, 각 계층(Layer)은 입력을 받아 변환(Transformation)을 적용하고 출력을 반환한다. 순차적 아키텍처(Sequential Architecture)에서는 한 계층의 출력이 다음 계층의 입력으로 사용된다. 이러한 반복적인 변환을 통해 신경망은 원시 수치 정보(Raw Numerical Information)를 목표 문제를 해결하는 데 점차 적합한 표현으로 변환한다.

가장 단순한 순전파 계산은 인공 뉴런(Artificial Neuron) 내부에서 이루어진다. 각각의 입력값에 대응하는 가중치(Weight)를 곱하고, 그 결과를 모두 합산한 후 편향(Bias) 항을 더한다. 이러한 가중합(Weighted Sum)은 활성화 함수가 적용되기 이전 뉴런의 선형 응답(Linear Response)을 나타낸다. 가중치는 입력 특징(Input Feature)의 상대적인 영향력을 결정하며, 편향은 입력값과 독립적으로 응답을 이동시킬 수 있도록 한다.

완전 연결 계층(Fully Connected Layer)에서는 여러 뉴런이 이러한 연산을 동시에 수행한다. 명시적인 반복문(Explicit Loop)을 통해 개별 가중합을 계산하는 대신, 전체 계산을 행렬 곱셈과 편향 덧셈으로 표현할 수 있다. 이러한 벡터화된 표현(Vectorized Formulation)은 구현을 단순화하고 계산 효율성(Computational Efficiency)을 향상시키며, 여러 샘플과 뉴런을 처리하기 위한 일관된 수학적 구조를 확립한다.

각각 D개의 수치 특징으로 표현되는 B개의 샘플을 포함하는 입력 행렬(Input Matrix) X를 고려해 보자. H개의 출력 뉴런(Output Neuron)을 가진 선형 계층(Linear Layer)은 D×H 차원의 가중치 행렬(Weight Matrix) W와 H개의 원소를 포함하는 편향 벡터(Bias Vector) b를 사용한다. 순전파 변환은 Z = XW + b로 표현되며, B×H 차원의 출력 행렬(Output Matrix)을 생성한다. 각 행(Row)은 하나의 샘플에 대응하고, 각 열(Column)은 하나의 뉴런 응답을 나타낸다.

편향 덧셈은 브로드캐스팅(Broadcasting)이라는 개념을 도입하며, 이는 NumPy를 사용하여 신경망을 구현할 때 특히 중요하다. 편향 벡터는 H개의 원소만 포함하지만 출력 행렬의 모든 행에 더해진다. 브로드캐스팅은 각 샘플에 대해 편향 벡터를 명시적으로 복제하지 않고도 이러한 연산을 수행할 수 있도록 한다. 이를 통해 전체 배치(Batch)에 걸쳐 수학적 일관성(Mathematical Consistency)을 유지하면서 불필요한 메모리 소비(Memory Consumption)를 줄일 수 있다.

선형 변환(Linear Transformation)만으로는 대부분의 신경망에 필요한 표현 능력(Expressive Capability)을 제공할 수 없다. 연속적인 선형 계층의 수와 관계없이 편향이 포함된 계층들의 합성은 여전히 아핀 변환(Affine Transformation)으로 유지된다. 활성화 함수는 비선형 동작(Nonlinear Behavior)을 도입하여 이러한 한계를 극복하며, 신경망이 복잡한 관계(Complex Relationship), 비선형 결정 경계(Nonlinear Decision Boundary), 계층적 특징 상호작용(Hierarchical Feature Interaction)을 표현할 수 있도록 한다.

대표적인 활성화 함수에는 정류 선형 유닛(Rectified Linear Unit, ReLU), 시그모이드(Sigmoid), 쌍곡 탄젠트(Hyperbolic Tangent, Tanh)가 있다. ReLU는 음수 값을 0으로 대체하면서 양수 값을 그대로 유지한다. 시그모이드는 수치 입력을 0과 1 사이의 범위로 변환하며, 쌍곡 탄젠트는 -1과 1 사이의 출력을 생성한다. 각각의 함수는 표현 학습(Representation Learning)과 이후의 기울기 전파(Gradient Propagation)에 영향을 미치는 서로 다른 계산 특성(Computational Characteristic)을 제공한다.

처음부터 신경망을 구현할 때 활성화 이전 값(Pre-activation Value)과 활성화 출력(Activation Output)을 구분하는 것은 중요하다. 활성화 이전 값은 가중합과 편향 덧셈의 결과를 나타내며, 활성화 출력은 변환을 거쳐 후속 계층(Subsequent Layer)으로 전달되는 값을 의미한다. 이러한 구분을 유지하면 개발자가 중간 계산(Intermediate Computation)을 검사하고 역전파(Backward Pass) 과정에서 도함수(Derivative)를 계산하는 데 필요한 정보를 보존할 수 있다.

다층 퍼셉트론(Multilayer Perceptron, MLP)은 여러 선형 계층과 활성화 계층(Activation Layer)을 연결하여 기본적인 순전파 계산을 확장한다. 첫 번째 계층은 원본 입력 특징(Original Input Feature)을 받아들이고, 중간 계층(Intermediate Layer)은 은닉 표현(Hidden Representation)을 구성하며, 최종 계층(Final Layer)은 작업별 출력(Task-specific Output)을 생성한다. 각 변환은 입력과 출력 사이의 전체 매핑(Mapping)에 기여하며, 신경망 아키텍처는 계산 시스템 내부에서 정보가 흐르는 방식을 결정한다.

최종 출력의 의미는 학습 목표(Learning Objective)에 따라 달라진다. 회귀 신경망(Regression Network)은 범위가 제한되지 않은 수치 예측값을 생성할 수 있으며, 이진 분류 신경망(Binary Classification Network)은 단일 로짓(Logit) 또는 시그모이드 활성화를 통해 얻은 확률(Probability)을 생성할 수 있다. 다중 클래스 분류 신경망(Multiclass Classification Network)은 일반적으로 로짓 벡터(Logit Vector)를 생성하며, 필요한 경우 소프트맥스 함수(Softmax Function)를 사용하여 이를 확률 분포(Probability Distribution)로 변환할 수 있다.

소프트맥스(Softmax)는 여러 로짓을 합계가 1인 음이 아닌 값(Nonnegative Value)으로 변환한다. 이 계산은 각각의 로짓에 지수 함수(Exponential Function)를 적용하고, 그 결과를 동일한 샘플에 포함된 모든 지수 변환 값의 합으로 나누는 과정으로 구성된다. 수치적으로 안정적인 구현(Numerically Stable Implementation)은 지수 연산을 수행하기 전에 최대 로짓(Maximum Logit)을 빼는 방식을 사용한다. 이를 통해 수학적 결과를 유지하면서 수치 오버플로(Numerical Overflow)가 발생할 가능성을 줄일 수 있다.

소프트웨어 공학(Software Engineering)의 관점에서 순전파는 일관된 계층 인터페이스(Layer Interface)를 통해 구현되어야 한다. 각 계층은 입력 배열(Input Array)을 받아 출력 배열(Output Array)을 반환하는 순전파 연산(Forward Operation)을 제공한다. 이러한 추상화(Abstraction)를 통해 주변 신경망이 개별 구성 요소의 내부 구현 세부 사항을 이해하지 않고도 선형 계층, 활성화 함수, 정규화 계층(Normalization Layer), 기타 계산 모듈(Computational Module)을 결합할 수 있다.

순차 컨테이너(Sequential Container)는 여러 계층을 하나의 완전한 신경망으로 구성하기 위한 편리한 메커니즘을 제공한다. 순전파 실행(Forward Execution) 과정에서 컨테이너는 지정된 순서에 따라 등록된 각 계층에 입력을 전달한다. 최종 계층에서 반환된 결과는 신경망의 출력이 된다. 이러한 설계는 아키텍처 구성(Architectural Composition)을 개별 계층의 계산으로부터 분리하며, 재사용 가능하고 유지보수가 용이한 프레임워크(Framework)의 개발을 지원한다.

순전파는 계산 그래프(Computation Graph)의 실행으로도 표현할 수 있다. 이러한 표현 방식에서는 연산(Operation)과 수치 값(Numerical Value)이 의존 관계(Dependency Relationship)를 통해 연결되며, 출력이 입력으로부터 어떻게 도출되는지를 설명한다. 각 연산은 필요한 입력이 준비된 이후에만 실행된다. 순차적 신경망(Sequential Neural Network)은 이러한 구조의 단순한 사례에 해당하지만, 분기(Branch)와 공유 구성 요소(Shared Component)를 포함하는 아키텍처는 보다 일반화된 의존성 관리(Dependency Management)를 필요로 한다.

순전파 실행 과정에서 생성되는 중간 값(Intermediate Value)은 학습에 필수적이다. 선형 계층은 가중치 기울기(Weight Gradient)가 해당 입력에 의존하기 때문에 입력값을 보존할 수 있으며, 활성화 계층은 활성화 이전 값 또는 활성화 출력을 보존할 수 있다. 이렇게 저장된 값은 계산 캐시(Computational Cache)를 구성하며, 역전파 과정에서 전체 순전파 계산을 불필요하게 반복하지 않고도 국소 도함수(Local Derivative)를 계산할 수 있도록 한다.

순전파 캐시(Forward Cache)의 설계는 계산 편의성(Computational Convenience)과 메모리 효율성(Memory Efficiency) 사이의 균형을 유지해야 한다. 모든 중간 값을 저장하면 도함수 계산은 단순해지지만, 신경망 깊이(Network Depth)와 배치 크기(Batch Size)가 증가함에 따라 메모리 요구량(Memory Requirement)도 증가한다. 최소 프레임워크(Minimal Framework)는 후속 역전파 연산에 필요한 정보만 보존해야 하며, 캐시된 값(Cached Value)이 올바른 순전파 실행 및 매개변수 상태(Parameter State)에 대응하도록 보장해야 한다.

특정 계층이 포함된 경우 순전파 실행은 학습(Training)과 추론(Inference) 과정에서 서로 다르게 동작한다. 드롭아웃(Dropout)은 학습 중에 선택된 활성화 값을 무작위로 비활성화하지만, 추론 과정에서는 이러한 확률적 변환(Stochastic Transformation)을 비활성화한다. 배치 정규화(Batch Normalization)는 일반적으로 학습 중에 현재 배치 통계량(Batch Statistics)을 사용하고, 추론 중에는 누적된 이동 통계량(Running Statistics)을 사용한다. 따라서 신뢰할 수 있는 프레임워크는 신경망 전체의 실행 모드(Execution Mode)를 제어하기 위한 명시적인 메커니즘을 제공해야 한다.

부동소수점 연산(Floating-point Arithmetic)은 정밀도(Precision)와 표현 가능 범위(Representable Range)가 제한되어 있기 때문에 수치적 안정성(Numerical Stability) 역시 중요한 고려 사항이다. 지나치게 큰 중간 값은 오버플로(Overflow)를 발생시킬 수 있으며, 극도로 작은 값은 수치적으로 유의미하지 않게 되거나 언더플로(Underflow)로 인해 0이 될 수 있다. 안정적인 활성화 함수 구현, 적절한 매개변수 초기화(Parameter Initialization), 중간 출력에 대한 신중한 모니터링(Monitoring)은 여러 계층에 걸쳐 신뢰할 수 있는 계산을 유지하는 데 도움이 된다.

텐서 형상 관리(Tensor Shape Management) 역시 올바른 순전파 실행을 위한 기본 요소이다. 모든 계층은 매개변수 구성(Parameter Configuration)과 호환되는 입력 차원(Input Dimension)을 받아야 하며, 후속 계층과 일관된 출력을 반환해야 한다. 잘못된 행렬 방향(Matrix Orientation), 의도하지 않은 브로드캐스팅, 잘못 배치된 배치 차원(Batch Dimension)은 실행 오류(Execution Error)를 발생시키거나 오류 메시지 없이 잘못된 결과를 생성할 수 있다. 명시적인 형상 검증(Shape Validation)은 프레임워크 개발 과정에서 이러한 문제를 더욱 쉽게 식별할 수 있도록 한다.

순전파 테스트(Forward Pass Testing)는 예상 출력을 수작업으로 계산할 수 있는 작고 결정론적인 예제(Deterministic Example)부터 시작해야 한다. 개발자는 개별 계층에 이미 알려진 가중치, 편향, 입력값을 할당하고 계산된 결과를 참조 계산(Reference Calculation)과 비교할 수 있다. 개별 구성 요소의 검증이 완료되면 여러 계층을 연결하여 완전한 신경망 전체에서 정보가 올바르게 흐르는지 확인할 수 있다.

순전파는 손실 평가(Loss Evaluation), 역전파(Backward Propagation), 기울기 누적(Gradient Accumulation), 매개변수 최적화(Parameter Optimization)를 위한 계산적 기반(Computational Foundation)을 확립한다. 순전파는 신경망이 무엇을 예측하는지, 어떠한 중간 표현(Intermediate Representation)이 구성되는지, 그리고 학습에 어떤 정보가 활용될 수 있는지를 결정한다. 이러한 과정을 명시적으로 구현함으로써 개발자는 기본 원리(First Principles)로부터 신경망 프레임워크를 구축하고, 검증하고, 디버깅(Debugging)하며, 확장하는 데 필요한 이해를 확보할 수 있다.

## 03.01 Backward Pass Concept

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

The backward pass is the computational process through which a neural network determines how its internal parameters influence the final loss. While the forward pass transforms input data into predictions, the backward pass propagates derivative information in the opposite direction. This process establishes the mathematical foundation for learning by identifying how changes in weights and biases affect the network\'s objective function.

When implementing neural networks from scratch, understanding the backward pass is essential because gradient calculations must be explicitly defined rather than delegated to an automatic differentiation engine. Developers must determine which intermediate values are required, how local derivatives are calculated, and how gradients are transferred between layers. These responsibilities reveal the internal mechanisms that enable neural networks to learn.

The backward pass begins after the forward pass has produced predictions and a loss function has evaluated their relationship to the target values. The resulting loss is generally represented as a scalar that summarizes the prediction error or another optimization objective. Differentiating this scalar with respect to the network output establishes the initial gradient signal from which subsequent gradient calculations proceed.

A gradient describes the sensitivity of a function to changes in its input variables. In neural networks, parameter gradients indicate how small changes in individual weights and biases influence the loss. A positive gradient indicates that increasing the corresponding parameter locally increases the loss, while a negative gradient indicates the opposite. The magnitude represents the local sensitivity of the objective to that parameter.

The mathematical principle underlying the backward pass is the chain rule of differentiation. Because a neural network consists of interconnected mathematical transformations, the relationship between an early parameter and the final loss is generally indirect. The chain rule makes it possible to calculate this relationship by combining the derivatives of individual operations along the computational paths connecting that parameter to the objective.

Backpropagation implements the chain rule efficiently by reusing derivative information calculated during reverse traversal of the network. Instead of independently differentiating the complete objective function with respect to every parameter, the algorithm propagates gradients through successive operations. This approach avoids redundant calculations and makes gradient-based learning computationally practical for networks containing large numbers of parameters.

The distinction between upstream gradients and local derivatives is fundamental to backward computation. An upstream gradient represents the sensitivity of the final loss to the output of a particular operation. A local derivative describes how that operation responds to changes in its own inputs or parameters. Combining these quantities produces gradients that can be transferred to preceding operations or stored for subsequent parameter updates.

Consider a linear layer whose forward transformation is expressed as Z = XW + b. During backward execution, the layer receives an upstream gradient representing the derivative of the loss with respect to Z. Using the input matrix X and the weight matrix W, the layer calculates gradients with respect to its weights, biases, and inputs. Each gradient serves a distinct purpose within the overall learning process.

If the upstream gradient is represented by G, the weight gradient is calculated as the product of the transpose of X and G. The input gradient is obtained by multiplying G by the transpose of W, while the bias gradient is calculated by summing G across the batch dimension. These operations preserve the dimensions of the corresponding parameters and inputs while accounting for their contributions to the final loss.

The input gradient calculated by a layer is particularly important because it becomes the upstream gradient received by the preceding layer. This transfer establishes a consistent communication mechanism between computational modules. A layer does not need to understand the entire network architecture or loss function because its backward operation depends only on the incoming gradient and the mathematical properties of its own transformation.

Activation functions introduce additional derivative calculations during the backward pass. For the Rectified Linear Unit, gradients are transmitted through positive pre-activation values and suppressed for negative values, with zero commonly selected as the derivative at the origin. Sigmoid and hyperbolic tangent functions use their activation outputs to calculate local derivatives, enabling efficient backward computation without repeating unnecessary forward operations.

In a multilayer perceptron, backward execution proceeds from the output layer toward the input layer. The gradient generated by the loss function first passes through the final computational operation and subsequently moves through hidden activation and linear layers. At each stage, local parameter gradients are calculated and the input gradient is transmitted backward, establishing a complete chain of derivative relationships throughout the network.

Intermediate values stored during the forward pass provide the information required for accurate backward computation. A linear layer generally needs its original input, while an activation layer may require its pre-activation values or activation outputs. Dropout requires the mask generated during forward execution, and normalization layers require relevant statistics and intermediate transformations to calculate their corresponding gradients.

These stored values constitute the forward cache, which connects forward and backward execution. An incorrectly designed cache may cause the backward pass to use outdated inputs, inconsistent parameter values, or intermediate results associated with another batch. Such errors can produce mathematically incorrect gradients even when forward predictions appear reasonable, making cache management a critical responsibility in a custom framework.

The backward pass can be understood more generally through the concept of a computation graph. Each operation in the graph establishes dependencies between input values and output values. During backward execution, these dependencies are traversed in reverse topological order so that gradient contributions from dependent operations are available before the derivatives of an earlier operation are calculated.

Computation graphs containing branches or shared parameters require gradient accumulation. When a numerical value contributes to multiple downstream operations, its total gradient is obtained by summing the contributions associated with all relevant computational paths. Overwriting an existing gradient instead of accumulating additional contributions would discard part of the derivative information and produce an incorrect representation of the objective\'s sensitivity.

Gradient accumulation must also be distinguished from gradient initialization and resetting. Parameter gradients may remain stored after a backward pass has completed, depending on the framework design. Before processing an independent optimization step, these stored gradients generally need to be cleared unless accumulation across multiple batches is intentional. Explicit gradient management prevents unintended interactions between successive training iterations.

The backward pass does not directly update network parameters. Its responsibility is to calculate the derivatives required by an optimization algorithm. Once gradients have been obtained, an optimizer such as stochastic gradient descent or Adam uses them to determine parameter updates. Separating differentiation from optimization improves modularity and allows different optimization strategies to operate on the same neural network implementation.

From a software engineering perspective, each differentiable layer should provide a consistent backward interface that complements its forward interface. The backward operation receives an upstream gradient, calculates any required parameter gradients, and returns the gradient with respect to its input. This design enables independently implemented layers to cooperate within sequential containers and more complex computational architectures.

Numerical stability is an important consideration during backward execution because gradients may become extremely small or excessively large as they propagate through multiple layers. Repeated multiplication by small derivatives can produce vanishing gradients, while multiplication by large derivatives can cause exploding gradients. These conditions can prevent effective learning or introduce numerical overflow, invalid values, and unstable parameter updates.

Gradient behavior is influenced by activation functions, parameter initialization, network depth, normalization mechanisms, and the structure of the computation graph. Monitoring gradient magnitudes across layers can help identify computational regions where learning signals become excessively weak or strong. In a from-scratch framework, direct access to gradient arrays provides valuable opportunities to investigate these problems at the level of individual operations.

The correctness of backward computation should be verified through gradient checking. This technique compares analytically calculated gradients against numerical approximations obtained by slightly perturbing individual parameters and measuring the resulting changes in the loss. Although numerical differentiation is too expensive for routine training, it provides a useful reference for validating manually implemented backward operations.

A reliable backward implementation should maintain consistent tensor shapes, preserve appropriate forward caches, accumulate gradient contributions correctly, and avoid unintended parameter modifications. Testing should begin with simple mathematical operations and individual layers before progressing to complete neural networks. This incremental validation strategy makes derivative errors easier to isolate and reduces the complexity of debugging interconnected computational components.

Ultimately, the backward pass transforms prediction errors into actionable mathematical information that supports neural network learning. Together with the forward pass, loss evaluation, and parameter optimization, it forms the central computational cycle of a trainable neural network. Implementing this mechanism from scratch provides the conceptual foundation for manual backpropagation, automatic differentiation, gradient validation, and the development of extensible deep learning frameworks.

역전파(Backward Pass)는 신경망(Neural Network)이 내부 매개변수(Parameter)가 최종 손실(Final Loss)에 어떠한 영향을 미치는지를 결정하는 계산 과정이다. 순전파(Forward Pass)가 입력 데이터를 예측값(Prediction)으로 변환하는 반면, 역전파는 미분 정보(Derivative Information)를 반대 방향으로 전달한다. 이러한 과정은 가중치(Weight)와 편향(Bias)의 변화가 신경망의 목적 함수(Objective Function)에 미치는 영향을 파악함으로써 학습을 위한 수학적 기반(Mathematical Foundation)을 확립한다.

신경망을 처음부터 구현(From Scratch)할 때 역전파를 이해하는 것은 필수적이다. 기울기 계산(Gradient Calculation)을 자동 미분 엔진(Automatic Differentiation Engine)에 위임하는 대신 명시적으로 정의해야 하기 때문이다. 개발자는 어떠한 중간 값(Intermediate Value)이 필요한지, 국소 도함수(Local Derivative)를 어떻게 계산하는지, 그리고 계층(Layer) 사이에서 기울기가 어떻게 전달되는지를 결정해야 한다. 이러한 구현 과정은 신경망의 학습을 가능하게 하는 내부 메커니즘(Internal Mechanism)을 명확하게 보여준다.

역전파는 순전파가 예측값을 생성하고 손실 함수(Loss Function)가 예측값과 목표값(Target Value) 사이의 관계를 평가한 이후에 시작된다. 결과로 얻어진 손실은 일반적으로 예측 오차(Prediction Error) 또는 다른 최적화 목표(Optimization Objective)를 요약하는 스칼라(Scalar)로 표현된다. 신경망 출력에 대해 이러한 스칼라 값을 미분함으로써 후속 기울기 계산의 출발점이 되는 초기 기울기 신호(Initial Gradient Signal)를 확립한다.

기울기(Gradient)는 입력 변수(Input Variable)의 변화에 대한 함수의 민감도(Sensitivity)를 나타낸다. 신경망에서 매개변수 기울기(Parameter Gradient)는 개별 가중치와 편향의 작은 변화가 손실에 어떠한 영향을 미치는지를 나타낸다. 양의 기울기(Positive Gradient)는 해당 매개변수를 증가시킬 때 국소적으로 손실이 증가함을 의미하며, 음의 기울기(Negative Gradient)는 그 반대를 의미한다. 기울기의 크기(Magnitude)는 해당 매개변수에 대한 목적 함수의 국소적 민감도(Local Sensitivity)를 나타낸다.

역전파의 기반이 되는 수학적 원리는 미분의 연쇄 법칙(Chain Rule of Differentiation)이다. 신경망은 서로 연결된 수학적 변환(Mathematical Transformation)으로 구성되므로 초기 계층의 매개변수와 최종 손실 사이의 관계는 일반적으로 간접적이다. 연쇄 법칙은 해당 매개변수와 목적 함수를 연결하는 계산 경로(Computational Path)를 따라 개별 연산의 도함수를 결합함으로써 이러한 관계를 계산할 수 있도록 한다.

오차 역전파 알고리즘(Backpropagation)은 신경망을 역방향으로 순회(Reverse Traversal)하는 과정에서 계산된 미분 정보를 재사용함으로써 연쇄 법칙을 효율적으로 구현한다. 모든 매개변수에 대해 전체 목적 함수를 독립적으로 미분하는 대신, 알고리즘은 연속적인 연산을 통해 기울기를 전달한다. 이러한 접근 방식은 중복 계산(Redundant Computation)을 방지하며, 많은 수의 매개변수를 포함하는 신경망에서도 기울기 기반 학습(Gradient-based Learning)을 계산적으로 실현할 수 있도록 한다.

상류 기울기(Upstream Gradient)와 국소 도함수(Local Derivative)를 구분하는 것은 역방향 계산(Backward Computation)의 기본이다. 상류 기울기는 특정 연산의 출력에 대한 최종 손실의 민감도를 나타낸다. 국소 도함수는 해당 연산이 자체 입력이나 매개변수의 변화에 어떻게 반응하는지를 설명한다. 이러한 두 요소를 결합하면 이전 연산(Preceding Operation)으로 전달하거나 이후의 매개변수 갱신(Parameter Update)을 위해 저장할 수 있는 기울기가 생성된다.

순전파 변환(Forward Transformation)이 Z = XW + b로 표현되는 선형 계층(Linear Layer)을 고려해 보자. 역전파 실행(Backward Execution) 과정에서 해당 계층은 Z에 대한 손실의 도함수를 나타내는 상류 기울기를 전달받는다. 입력 행렬(Input Matrix) X와 가중치 행렬(Weight Matrix) W를 사용하여 가중치, 편향, 입력에 대한 기울기를 각각 계산한다. 각각의 기울기는 전체 학습 과정(Learning Process)에서 서로 다른 역할을 수행한다.

상류 기울기를 G로 표현하면 가중치 기울기(Weight Gradient)는 X의 전치 행렬(Transpose Matrix)과 G의 행렬 곱셈(Matrix Multiplication)을 통해 계산된다. 입력 기울기(Input Gradient)는 G와 W의 전치 행렬을 곱하여 얻으며, 편향 기울기(Bias Gradient)는 배치 차원(Batch Dimension)을 따라 G를 합산하여 계산한다. 이러한 연산은 최종 손실에 대한 각 요소의 기여도를 반영하면서 대응하는 매개변수와 입력의 차원(Dimension)을 유지한다.

계층에서 계산된 입력 기울기는 이전 계층이 전달받는 상류 기울기가 되기 때문에 특히 중요하다. 이러한 전달 과정은 계산 모듈(Computational Module) 사이에 일관된 통신 메커니즘(Communication Mechanism)을 확립한다. 개별 계층의 역전파 연산은 전달받은 기울기와 자체 변환의 수학적 특성(Mathematical Property)에만 의존하므로 전체 신경망 아키텍처(Neural Network Architecture)나 손실 함수의 내부 구조를 이해할 필요가 없다.

활성화 함수(Activation Function)는 역전파 과정에서 추가적인 도함수 계산을 도입한다. 정류 선형 유닛(Rectified Linear Unit, ReLU)의 경우 양의 활성화 이전 값(Pre-activation Value)을 통해 기울기가 전달되고, 음의 값에서는 기울기가 차단되며, 원점에서는 일반적으로 도함수를 0으로 선택한다. 시그모이드(Sigmoid)와 쌍곡 탄젠트(Hyperbolic Tangent, Tanh) 함수는 활성화 출력(Activation Output)을 사용하여 국소 도함수를 계산함으로써 불필요한 순전파 연산을 반복하지 않고 효율적인 역방향 계산을 수행할 수 있도록 한다.

다층 퍼셉트론(Multilayer Perceptron, MLP)에서 역전파 실행은 출력 계층(Output Layer)에서 입력 계층(Input Layer) 방향으로 진행된다. 손실 함수에서 생성된 기울기는 먼저 최종 계산 연산을 통과한 후 은닉 활성화 계층(Hidden Activation Layer)과 선형 계층을 차례로 거쳐 이동한다. 각 단계에서 국소 매개변수 기울기(Local Parameter Gradient)가 계산되고 입력 기울기가 역방향으로 전달되면서 신경망 전체에 걸쳐 완전한 미분 관계(Derivative Relationship)의 연쇄가 확립된다.

순전파 과정에서 저장된 중간 값은 정확한 역방향 계산에 필요한 정보를 제공한다. 선형 계층은 일반적으로 원래의 입력값을 필요로 하며, 활성화 계층(Activation Layer)은 활성화 이전 값 또는 활성화 출력을 필요로 할 수 있다. 드롭아웃(Dropout)은 순전파 실행 중에 생성된 마스크(Mask)를 필요로 하며, 정규화 계층(Normalization Layer)은 대응하는 기울기를 계산하기 위해 관련 통계량(Statistics)과 중간 변환(Intermediate Transformation)을 필요로 한다.

이렇게 저장된 값은 순전파와 역전파 실행을 연결하는 순전파 캐시(Forward Cache)를 구성한다. 잘못 설계된 캐시는 역전파 과정에서 오래된 입력값(Outdated Input), 일관되지 않은 매개변수 값(Inconsistent Parameter Value), 또는 다른 배치와 관련된 중간 결과를 사용하게 할 수 있다. 이러한 오류는 순전파 예측값이 정상적으로 보이는 경우에도 수학적으로 잘못된 기울기를 생성할 수 있으므로, 캐시 관리(Cache Management)는 사용자 정의 프레임워크(Custom Framework)의 핵심적인 책임이 된다.

역전파는 계산 그래프(Computation Graph)의 개념을 통해 보다 일반적으로 이해할 수 있다. 그래프의 각 연산은 입력값과 출력값 사이의 의존 관계(Dependency Relationship)를 확립한다. 역전파 실행 과정에서는 이러한 의존 관계를 역위상 순서(Reverse Topological Order)에 따라 순회한다. 이를 통해 이전 연산의 도함수를 계산하기 전에 해당 연산에 의존하는 후속 연산들의 기울기 기여분(Gradient Contribution)이 모두 준비되도록 한다.

분기(Branch) 또는 공유 매개변수(Shared Parameter)를 포함하는 계산 그래프는 기울기 누적(Gradient Accumulation)을 필요로 한다. 하나의 수치 값이 여러 하류 연산(Downstream Operation)에 기여하는 경우, 해당 값의 전체 기울기(Total Gradient)는 관련된 모든 계산 경로에서 발생하는 기여분을 합산하여 얻는다. 추가적인 기여분을 누적하는 대신 기존 기울기를 덮어쓰면(Overwriting) 미분 정보의 일부가 손실되어 목적 함수의 민감도를 잘못 표현하게 된다.

기울기 누적은 기울기 초기화(Gradient Initialization) 및 기울기 초기화 또는 재설정(Gradient Resetting)과도 구분되어야 한다. 프레임워크 설계에 따라 역전파가 완료된 이후에도 매개변수 기울기가 저장된 상태로 유지될 수 있다. 여러 배치에 걸쳐 의도적으로 기울기를 누적하는 경우가 아니라면, 독립적인 최적화 단계(Optimization Step)를 처리하기 전에 일반적으로 저장된 기울기를 초기화해야 한다. 명시적인 기울기 관리(Gradient Management)는 연속적인 학습 반복(Training Iteration) 사이에서 의도하지 않은 상호작용이 발생하는 것을 방지한다.

역전파는 신경망의 매개변수를 직접 갱신하지 않는다. 역전파의 역할은 최적화 알고리즘(Optimization Algorithm)에 필요한 도함수를 계산하는 것이다. 기울기가 계산되면 확률적 경사 하강법(Stochastic Gradient Descent, SGD) 또는 Adam과 같은 최적화기(Optimizer)가 이를 사용하여 매개변수 갱신을 결정한다. 미분(Differentiation)과 최적화(Optimization)를 분리하면 모듈성(Modularity)이 향상되며, 동일한 신경망 구현에서 서로 다른 최적화 전략(Optimization Strategy)을 사용할 수 있다.

소프트웨어 공학(Software Engineering)의 관점에서 미분 가능한 각 계층(Differentiable Layer)은 순전파 인터페이스(Forward Interface)를 보완하는 일관된 역전파 인터페이스(Backward Interface)를 제공해야 한다. 역전파 연산은 상류 기울기를 전달받아 필요한 매개변수 기울기를 계산하고, 자체 입력에 대한 기울기를 반환한다. 이러한 설계는 독립적으로 구현된 계층들이 순차 컨테이너(Sequential Container)와 더욱 복잡한 계산 아키텍처(Computational Architecture) 내부에서 상호 협력할 수 있도록 한다.

기울기가 여러 계층을 통해 전달되는 과정에서 극도로 작아지거나 지나치게 커질 수 있기 때문에 수치적 안정성(Numerical Stability)은 역전파 실행의 중요한 고려 사항이다. 작은 도함수를 반복적으로 곱하면 기울기 소실(Vanishing Gradient)이 발생할 수 있으며, 큰 도함수를 반복적으로 곱하면 기울기 폭발(Exploding Gradient)이 발생할 수 있다. 이러한 현상은 효과적인 학습을 방해하거나 수치 오버플로(Numerical Overflow), 유효하지 않은 값(Invalid Value), 불안정한 매개변수 갱신(Unstable Parameter Update)을 유발할 수 있다.

기울기 동작(Gradient Behavior)은 활성화 함수, 매개변수 초기화(Parameter Initialization), 신경망 깊이(Network Depth), 정규화 메커니즘(Normalization Mechanism), 계산 그래프의 구조에 영향을 받는다. 계층별 기울기 크기(Gradient Magnitude)를 모니터링하면 학습 신호(Learning Signal)가 지나치게 약해지거나 강해지는 계산 영역을 식별하는 데 도움이 된다. 처음부터 구현한 프레임워크에서는 기울기 배열(Gradient Array)에 직접 접근할 수 있으므로 개별 연산 수준에서 이러한 문제를 조사할 수 있는 유용한 기회를 제공한다.

역방향 계산의 정확성(Correctness)은 기울기 검증(Gradient Checking)을 통해 확인해야 한다. 이 기법은 개별 매개변수에 작은 섭동(Perturbation)을 가하고 그에 따른 손실의 변화를 측정하여 얻은 수치적 근사값(Numerical Approximation)과 해석적으로 계산된 기울기(Analytically Calculated Gradient)를 비교한다. 수치 미분(Numerical Differentiation)은 일반적인 학습 과정에서 사용하기에는 계산 비용(Computational Cost)이 지나치게 높지만, 수동으로 구현된 역전파 연산을 검증하기 위한 유용한 참조 기준(Reference)을 제공한다.

신뢰할 수 있는 역전파 구현(Backward Implementation)은 일관된 텐서 형상(Tensor Shape)을 유지하고, 적절한 순전파 캐시를 보존하며, 기울기 기여분을 정확하게 누적하고, 의도하지 않은 매개변수 변경(Parameter Modification)을 방지해야 한다. 테스트(Testing)는 단순한 수학적 연산과 개별 계층에서 시작하여 완전한 신경망으로 점차 확장되어야 한다. 이러한 점진적 검증 전략(Incremental Validation Strategy)은 미분 계산 오류(Derivative Error)를 더욱 쉽게 분리하고 상호 연결된 계산 구성 요소의 디버깅(Debugging) 복잡성을 줄여준다.

궁극적으로 역전파는 예측 오차를 신경망 학습에 활용할 수 있는 수학적 정보(Mathematical Information)로 변환한다. 순전파, 손실 평가(Loss Evaluation), 매개변수 최적화(Parameter Optimization)와 함께 학습 가능한 신경망(Trainable Neural Network)의 핵심 계산 순환 구조(Computational Cycle)를 형성한다. 이러한 메커니즘을 처음부터 구현하는 것은 수동 역전파(Manual Backpropagation), 자동 미분(Automatic Differentiation), 기울기 검증(Gradient Validation), 확장 가능한 딥러닝 프레임워크(Extensible Deep Learning Framework)의 개발을 위한 개념적 기반(Conceptual Foundation)을 제공한다.

## 03.02 Chain Rule Derivation

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

The chain rule is a fundamental principle of differential calculus that explains how to calculate derivatives of composite functions. In neural networks, predictions are generated through successive mathematical transformations, making the final output dependent on numerous intermediate variables and parameters. The chain rule provides a systematic mechanism for determining how changes in these variables influence the final objective function.

When implementing neural networks from scratch, understanding the derivation of the chain rule is essential for constructing mathematically correct backward operations. Rather than treating backpropagation as a predefined algorithm, developers can derive gradient calculations directly from the relationships between interconnected functions. This understanding establishes a foundation for manual differentiation, computation graph traversal, and automatic differentiation.

Consider a simple composite function in which an intermediate variable u is defined as u = g(x), and an output variable y is defined as y = f(u). The complete relationship between x and y can therefore be expressed as y = f(g(x)). Although the output does not explicitly depend on x within the outer function, changes in x influence u, which subsequently influences y through the inner and outer transformations.

The chain rule states that the derivative of y with respect to x is obtained by multiplying the derivative of y with respect to u by the derivative of u with respect to x. This relationship is expressed as dy/dx = (dy/du)(du/dx). The first derivative describes the sensitivity of the outer function to its input, while the second derivative describes the sensitivity of the intermediate variable to the original input.

The derivation begins by considering a small perturbation Δx applied to the input variable x. This perturbation produces a corresponding change Δu in the intermediate variable and a subsequent change Δy in the output variable. When Δu is nonzero, the overall rate of change Δy/Δx can be expressed as the product of Δy/Δu and Δu/Δx. This decomposition connects the total change to the changes occurring within individual transformations.

As the input perturbation approaches zero, the difference quotients approach their corresponding derivatives when the functions are differentiable. The resulting relationship becomes dy/dx = (dy/du)(du/dx). More generally, differentiability provides a local linear approximation of each function, establishing the same result even when the intermediate change is zero. The chain rule therefore follows from the composition of local linear approximations.

For example, consider the composite function y = (3x + 2)². Introducing the intermediate variable u = 3x + 2 separates the calculation into a linear transformation and a squaring operation. The derivative du/dx equals 3, while dy/du equals 2u. Applying the chain rule produces dy/dx = 6u, which becomes 6(3x + 2), or equivalently 18x + 12, after substituting the intermediate expression.

This example demonstrates that complex derivatives can be calculated by decomposing mathematical expressions into simpler operations. Instead of differentiating the complete expression directly, each operation contributes its own local derivative. The resulting derivatives are combined according to the dependencies between operations, providing a scalable mathematical strategy for differentiating increasingly complex computational systems.

The chain rule naturally extends to functions containing multiple successive transformations. Suppose a variable x is transformed into u, then into v, and finally into y. The derivative of y with respect to x becomes the product of dy/dv, dv/du, and du/dx. Each additional transformation introduces another local derivative, allowing the overall sensitivity to be calculated through a sequence of interconnected derivative relationships.

A neural network follows this compositional structure because each layer transforms the output of the preceding layer. Linear transformations, activation functions, and other computational modules collectively define the relationship between the original input and the final prediction. When a loss function is applied to the prediction, the resulting scalar objective becomes a composite function of the network\'s inputs and trainable parameters.

Consider an artificial neuron that calculates a pre-activation value z = wx + b, followed by an activation a = f(z) and a scalar loss L = ℓ(a). The weight w influences the loss indirectly through the pre-activation and activation values. Applying the chain rule gives the weight gradient as ∂L/∂w = (∂L/∂a)(∂a/∂z)(∂z/∂w), connecting the parameter to the final learning objective.

Because the derivative of z with respect to w equals x, the weight gradient becomes the product of the loss derivative, the activation derivative, and the original input. Similarly, the derivative of z with respect to b equals one, while its derivative with respect to x equals w. These local relationships allow the gradients of weights, biases, and inputs to be calculated using the same upstream derivative information.

The distinction between total derivatives and partial derivatives becomes important when extending the chain rule to functions with multiple input variables. A partial derivative measures the sensitivity of a function to one variable while holding other independent variables constant. A total derivative accounts for all relevant dependencies through which a variable influences the final result, including indirect relationships involving intermediate computations.

Suppose a scalar output L depends on two intermediate variables u and v, both of which depend on x. The derivative of L with respect to x is expressed as dL/dx = (∂L/∂u)(du/dx) + (∂L/∂v)(dv/dx). Unlike a purely sequential composition, this structure contains multiple dependency paths. Each path contributes to the total derivative, and these contributions must be summed to obtain the correct result.

This multivariable extension explains why gradient accumulation is necessary in computation graphs containing branches and shared parameters. When a parameter participates in several downstream operations, its influence on the final loss cannot be represented by a single derivative path. The backward pass must collect and combine all relevant contributions, ensuring that the calculated gradient reflects the complete computational dependency structure.

For vector-valued functions, local derivatives are represented using Jacobian matrices. A Jacobian contains the partial derivatives of each output component with respect to each input component. If a vector transformation maps n input values into m output values, its Jacobian has dimensions m by n. This representation generalizes scalar differentiation to the multidimensional transformations commonly encountered in neural network layers.

When two vector-valued functions are composed, their Jacobian matrices are combined through matrix multiplication in the appropriate order. If u = g(x) and y = f(u), the composite Jacobian is expressed as J(y,x) = J(y,u)J(u,x). Unlike scalar multiplication, matrix multiplication is generally not commutative, making the ordering and dimensions of local derivatives essential for mathematically correct gradient propagation.

In practical neural network training, explicitly constructing complete Jacobian matrices is often unnecessary and computationally expensive. Because the final loss is generally scalar, backward computation can propagate gradients through vector-Jacobian products. Under a column-gradient convention, an operation with Jacobian J transforms an upstream gradient g into Jᵀg. This formulation computes the required input gradient without materializing the complete Jacobian.

The chain rule also provides the mathematical justification for reverse-mode automatic differentiation. During forward execution, computational operations produce intermediate values and establish dependency relationships. During backward execution, local derivatives are evaluated using these values, and gradient contributions are propagated in reverse order. Reusing previously calculated derivatives avoids independently differentiating the entire network with respect to every parameter.

A from-scratch framework can implement this principle by assigning a forward operation and a corresponding backward operation to each computational module. The backward operation receives an upstream gradient and combines it with the local derivative of its transformation. The resulting input gradient is returned to preceding modules, while parameter gradients are stored separately for later use by an optimization algorithm.

The repeated multiplication of local derivatives has important consequences for deep neural networks. When derivative magnitudes remain consistently small along a computational path, the resulting gradient may diminish rapidly as the number of transformations increases. Conversely, repeated multiplication by large derivatives can amplify gradient magnitudes. These mechanisms contribute to the vanishing and exploding gradient problems encountered during deep network training.

Although the chain rule is mathematically exact for differentiable functions, its implementation must account for finite-precision arithmetic and operations that are not differentiable everywhere. For example, the ReLU activation function is not differentiable at zero, so implementations commonly select a conventional subgradient value at that point. Such conventions allow practical backward computation while preserving correct derivatives wherever they are uniquely defined.

Ultimately, the chain rule connects elementary differential calculus with the complete learning mechanism of neural networks. Its derivation explains why gradients are multiplied along sequential computational paths, summed across branching dependencies, and propagated backward through interconnected operations. Understanding these relationships provides the mathematical foundation for manual backpropagation, layer-level gradient implementation, computation graph differentiation, and reliable gradient checking.

연쇄 법칙(Chain Rule)은 합성 함수(Composite Function)의 도함수를 계산하는 방법을 설명하는 미분학(Differential Calculus)의 기본 원리이다. 신경망(Neural Network)에서는 일련의 수학적 변환(Mathematical Transformation)을 통해 예측값(Prediction)이 생성되므로 최종 출력은 수많은 중간 변수(Intermediate Variable)와 매개변수(Parameter)에 의존한다. 연쇄 법칙은 이러한 변수의 변화가 최종 목적 함수(Objective Function)에 어떠한 영향을 미치는지를 결정하기 위한 체계적인 메커니즘을 제공한다.

신경망을 처음부터 구현(From Scratch)할 때 연쇄 법칙의 유도 과정(Derivation)을 이해하는 것은 수학적으로 정확한 역전파 연산(Backward Operation)을 구성하는 데 필수적이다. 개발자는 오차 역전파(Backpropagation)를 사전 정의된 알고리즘으로 취급하는 대신, 서로 연결된 함수 사이의 관계로부터 기울기 계산(Gradient Calculation)을 직접 유도할 수 있다. 이러한 이해는 수동 미분(Manual Differentiation), 계산 그래프 순회(Computation Graph Traversal), 자동 미분(Automatic Differentiation)의 기반을 확립한다.

중간 변수 u가 u = g(x)로 정의되고, 출력 변수(Output Variable) y가 y = f(u)로 정의되는 단순한 합성 함수를 고려해 보자. x와 y 사이의 전체 관계는 y = f(g(x))로 표현할 수 있다. 외부 함수(Outer Function) 내부에서 출력이 x에 명시적으로 의존하지는 않지만, x의 변화는 u에 영향을 미치며, 이후 내부 함수(Inner Function)와 외부 함수의 변환을 통해 y에 영향을 미친다.

연쇄 법칙에 따르면 x에 대한 y의 도함수(Derivative)는 u에 대한 y의 도함수와 x에 대한 u의 도함수를 곱하여 얻을 수 있다. 이러한 관계는 dy/dx = (dy/du)(du/dx)로 표현된다. 첫 번째 도함수는 입력에 대한 외부 함수의 민감도(Sensitivity)를 설명하며, 두 번째 도함수는 원래 입력에 대한 중간 변수의 민감도를 설명한다.

유도 과정은 입력 변수(Input Variable) x에 적용되는 작은 섭동(Perturbation) Δx를 고려하는 것으로 시작된다. 이러한 섭동은 중간 변수에 대응하는 변화량 Δu를 발생시키고, 이후 출력 변수에 변화량 Δy를 발생시킨다. Δu가 0이 아닌 경우 전체 변화율(Rate of Change) Δy/Δx는 Δy/Δu와 Δu/Δx의 곱으로 표현할 수 있다. 이러한 분해(Decomposition)는 전체 변화량을 개별 변환 내부에서 발생하는 변화량과 연결한다.

입력 섭동(Input Perturbation)이 0에 가까워짐에 따라 함수가 미분 가능(Differentiable)하다면 차분 몫(Difference Quotient)은 각각에 대응하는 도함수에 가까워진다. 그 결과 관계식은 dy/dx = (dy/du)(du/dx)가 된다. 보다 일반적으로 미분 가능성(Differentiability)은 각 함수의 국소 선형 근사(Local Linear Approximation)를 제공하므로 중간 변화량이 0인 경우에도 동일한 결과를 확립할 수 있다. 따라서 연쇄 법칙은 국소 선형 근사의 합성(Composition)으로부터 도출된다.

예를 들어, 합성 함수 y = (3x + 2)²을 고려해 보자. 중간 변수 u = 3x + 2를 도입하면 계산을 선형 변환(Linear Transformation)과 제곱 연산(Squaring Operation)으로 분리할 수 있다. 도함수 du/dx는 3이며, dy/du는 2u이다. 연쇄 법칙을 적용하면 dy/dx = 6u가 되고, 중간 변수의 표현식을 대입(Substitution)하면 6(3x + 2), 또는 이와 동등한 18x + 12를 얻을 수 있다.

이러한 예제는 수학적 표현식(Mathematical Expression)을 보다 단순한 연산으로 분해함으로써 복잡한 도함수를 계산할 수 있음을 보여준다. 전체 표현식을 직접 미분하는 대신 각 연산은 자체적인 국소 도함수(Local Derivative)를 제공한다. 이렇게 얻어진 도함수는 연산 사이의 의존 관계(Dependency Relationship)에 따라 결합되며, 점차 복잡해지는 계산 시스템(Computational System)을 미분하기 위한 확장 가능한 수학적 전략(Scalable Mathematical Strategy)을 제공한다.

연쇄 법칙은 여러 개의 연속적인 변환(Successive Transformation)을 포함하는 함수로 자연스럽게 확장된다. 변수 x가 u로 변환되고, 이후 v로 변환된 다음 최종적으로 y로 변환된다고 가정하자. x에 대한 y의 도함수는 dy/dv, dv/du, du/dx의 곱으로 표현된다. 추가되는 각각의 변환은 또 하나의 국소 도함수를 도입하며, 이를 통해 서로 연결된 일련의 미분 관계(Derivative Relationship)를 이용하여 전체 민감도(Overall Sensitivity)를 계산할 수 있다.

신경망은 각 계층(Layer)이 이전 계층(Preceding Layer)의 출력을 변환하기 때문에 이러한 합성 구조(Compositional Structure)를 따른다. 선형 변환, 활성화 함수(Activation Function), 기타 계산 모듈(Computational Module)은 원래 입력과 최종 예측값 사이의 관계를 종합적으로 정의한다. 예측값에 손실 함수(Loss Function)를 적용하면 결과로 얻어지는 스칼라 목적 함수(Scalar Objective)는 신경망의 입력과 학습 가능한 매개변수(Trainable Parameter)에 대한 합성 함수가 된다.

활성화 이전 값(Pre-activation Value) z = wx + b를 계산한 후 활성화 값(Activation Value) a = f(z)와 스칼라 손실(Scalar Loss) L = ℓ(a)를 계산하는 인공 뉴런(Artificial Neuron)을 고려해 보자. 가중치(Weight) w는 활성화 이전 값과 활성화 값을 통해 간접적으로 손실에 영향을 미친다. 연쇄 법칙을 적용하면 가중치 기울기(Weight Gradient)는 ∂L/∂w = (∂L/∂a)(∂a/∂z)(∂z/∂w)로 표현되며, 해당 매개변수를 최종 학습 목표(Learning Objective)와 연결한다.

w에 대한 z의 도함수는 x와 같으므로 가중치 기울기는 손실 도함수(Loss Derivative), 활성화 도함수(Activation Derivative), 원래 입력값(Original Input)의 곱이 된다. 마찬가지로 편향(Bias) b에 대한 z의 도함수는 1이며, x에 대한 도함수는 w이다. 이러한 국소 관계(Local Relationship)를 이용하면 동일한 상류 미분 정보(Upstream Derivative Information)를 사용하여 가중치, 편향, 입력에 대한 기울기를 계산할 수 있다.

여러 입력 변수(Input Variable)를 가진 함수로 연쇄 법칙을 확장할 때 전미분(Total Derivative)과 편미분(Partial Derivative)을 구분하는 것이 중요해진다. 편미분은 다른 독립 변수(Independent Variable)를 일정하게 유지하면서 하나의 변수에 대한 함수의 민감도를 측정한다. 전미분은 중간 계산(Intermediate Computation)을 포함하는 간접적인 관계까지 고려하여 특정 변수가 최종 결과에 영향을 미치는 모든 관련 의존 관계(Dependency Relationship)를 반영한다.

스칼라 출력(Scalar Output) L이 두 개의 중간 변수 u와 v에 의존하고, 두 변수 모두 x에 의존한다고 가정하자. x에 대한 L의 도함수는 dL/dx = (∂L/∂u)(du/dx) + (∂L/∂v)(dv/dx)로 표현된다. 순수한 순차적 합성(Sequential Composition)과 달리 이러한 구조에는 여러 의존 경로(Dependency Path)가 포함된다. 각각의 경로는 전체 도함수에 기여하며, 정확한 결과를 얻기 위해서는 이러한 기여분(Contribution)을 모두 합산해야 한다.

이러한 다변수 확장(Multivariable Extension)은 분기(Branch)와 공유 매개변수(Shared Parameter)를 포함하는 계산 그래프에서 기울기 누적(Gradient Accumulation)이 필요한 이유를 설명한다. 하나의 매개변수가 여러 하류 연산(Downstream Operation)에 참여하는 경우, 최종 손실에 대한 해당 매개변수의 영향은 단일 미분 경로(Derivative Path)로 표현할 수 없다. 역전파는 관련된 모든 기여분을 수집하고 결합하여 계산된 기울기가 전체 계산 의존 구조(Computational Dependency Structure)를 반영하도록 해야 한다.

벡터값 함수(Vector-valued Function)의 경우 국소 도함수는 야코비안 행렬(Jacobian Matrix)을 사용하여 표현된다. 야코비안(Jacobian)은 각 입력 성분(Input Component)에 대한 각 출력 성분(Output Component)의 편도함수(Partial Derivative)를 포함한다. 벡터 변환(Vector Transformation)이 n개의 입력값을 m개의 출력값으로 매핑(Mapping)하는 경우, 야코비안은 m×n 차원을 가진다. 이러한 표현 방식은 스칼라 미분(Scalar Differentiation)을 신경망 계층에서 일반적으로 사용되는 다차원 변환(Multidimensional Transformation)으로 일반화한다.

두 개의 벡터값 함수가 합성될 때 각각의 야코비안 행렬은 적절한 순서의 행렬 곱셈(Matrix Multiplication)을 통해 결합된다. u = g(x)이고 y = f(u)인 경우 합성 야코비안(Composite Jacobian)은 J(y,x) = J(y,u)J(u,x)로 표현된다. 스칼라 곱셈(Scalar Multiplication)과 달리 행렬 곱셈은 일반적으로 교환 법칙(Commutative Law)이 성립하지 않으므로 국소 도함수의 순서와 차원(Dimension)은 수학적으로 정확한 기울기 전파(Gradient Propagation)에 필수적이다.

실제 신경망 학습(Neural Network Training)에서 완전한 야코비안 행렬을 명시적으로 구성하는 것은 불필요한 경우가 많으며 계산 비용(Computational Cost)도 높다. 최종 손실은 일반적으로 스칼라이므로 역방향 계산(Backward Computation)은 벡터-야코비안 곱(Vector-Jacobian Product, VJP)을 통해 기울기를 전달할 수 있다. 열벡터 기울기 규약(Column-gradient Convention)에서 야코비안 J를 가진 연산은 상류 기울기 g를 Jᵀg로 변환한다. 이러한 표현 방식은 전체 야코비안 행렬을 실제로 생성하지 않고도 필요한 입력 기울기(Input Gradient)를 계산한다.

연쇄 법칙은 역방향 자동 미분(Reverse-mode Automatic Differentiation)에 대한 수학적 근거(Mathematical Justification)도 제공한다. 순전파 실행(Forward Execution) 과정에서 계산 연산은 중간 값을 생성하고 의존 관계를 확립한다. 역전파 실행(Backward Execution) 과정에서는 이러한 값을 사용하여 국소 도함수를 평가하고, 기울기 기여분(Gradient Contribution)을 역순(Reverse Order)으로 전달한다. 이전에 계산된 도함수를 재사용함으로써 모든 매개변수에 대해 전체 신경망을 독립적으로 미분하는 과정을 방지할 수 있다.

처음부터 구현한 프레임워크(From-scratch Framework)는 각 계산 모듈에 순전파 연산(Forward Operation)과 이에 대응하는 역전파 연산(Backward Operation)을 할당함으로써 이러한 원리를 구현할 수 있다. 역전파 연산은 상류 기울기(Upstream Gradient)를 전달받아 자체 변환의 국소 도함수와 결합한다. 결과로 얻어진 입력 기울기는 이전 모듈(Preceding Module)로 반환되며, 매개변수 기울기(Parameter Gradient)는 이후 최적화 알고리즘(Optimization Algorithm)에서 사용할 수 있도록 별도로 저장된다.

국소 도함수의 반복적인 곱셈은 심층 신경망(Deep Neural Network)에 중요한 영향을 미친다. 계산 경로를 따라 도함수의 크기(Derivative Magnitude)가 지속적으로 작게 유지되면 변환의 수가 증가함에 따라 결과 기울기가 급격히 감소할 수 있다. 반대로 큰 도함수를 반복적으로 곱하면 기울기의 크기가 증폭될 수 있다. 이러한 메커니즘은 심층 신경망 학습 과정에서 발생하는 기울기 소실(Vanishing Gradient)과 기울기 폭발(Exploding Gradient) 문제의 원인이 된다.

연쇄 법칙은 미분 가능한 함수에 대해 수학적으로 정확하지만, 실제 구현에서는 유한 정밀도 연산(Finite-precision Arithmetic)과 모든 지점에서 미분 가능하지 않은 연산을 고려해야 한다. 예를 들어, 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수는 0에서 미분 가능하지 않으므로 구현에서는 일반적으로 해당 지점에 관례적인 부분기울기(Subgradient) 값을 선택한다. 이러한 규약(Convention)은 도함수가 유일하게 정의되는 모든 지점에서 정확한 도함수를 유지하면서 실용적인 역방향 계산을 가능하게 한다.

궁극적으로 연쇄 법칙은 기초 미분학(Elementary Differential Calculus)을 신경망의 전체 학습 메커니즘(Learning Mechanism)과 연결한다. 연쇄 법칙의 유도 과정은 기울기가 순차적 계산 경로(Sequential Computational Path)를 따라 곱해지고, 분기 의존 관계(Branching Dependency)에 걸쳐 합산되며, 서로 연결된 연산을 통해 역방향으로 전달되는 이유를 설명한다. 이러한 관계를 이해하는 것은 수동 역전파(Manual Backpropagation), 계층 수준 기울기 구현(Layer-level Gradient Implementation), 계산 그래프 미분(Computation Graph Differentiation), 신뢰할 수 있는 기울기 검증(Gradient Checking)을 위한 수학적 기반(Mathematical Foundation)을 제공한다.

## 03.03 Manual Backpropagation Example

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Manual backpropagation provides a practical method for understanding how neural networks calculate gradients and learn from prediction errors. By performing forward and backward calculations explicitly, developers can observe the mathematical relationships between inputs, weights, biases, activations, and loss values. This approach connects the theoretical principles of differentiation with the actual computational procedures used during neural network training.

When building a neural network from scratch, a small numerical example is particularly useful because every intermediate value can be inspected and verified independently. A network containing a limited number of neurons allows developers to calculate predictions, evaluate the loss, derive gradients, and update parameters without relying on automatic differentiation. The same mathematical principles can subsequently be extended to larger architectures.

Consider an illustrative neural network containing two input features, two hidden neurons, and one output neuron. The hidden neurons use the Rectified Linear Unit activation function, while the output neuron performs a linear transformation suitable for regression. The network processes a single training sample and uses a squared error objective to measure the difference between its predicted output and the corresponding target value.

Suppose the input features are x₁ = 1.0 and x₂ = 2.0, while the target output is t = 1.0. The first hidden neuron uses weights w₁₁ = 0.2 and w₁₂ = 0.3 with bias b₁ = 0.1. The second hidden neuron uses weights w₂₁ = 0.4 and w₂₂ = −0.2 with bias b₂ = 0.1. These deliberately selected numerical values simplify manual calculations while preserving the essential characteristics of a multilayer neural network.

The forward pass begins by calculating the weighted sum of the first hidden neuron. Its pre-activation value is expressed as z₁ = w₁₁x₁ + w₁₂x₂ + b₁. Substituting the numerical values produces z₁ = 0.2 × 1.0 + 0.3 × 2.0 + 0.1 = 0.9. Applying the ReLU activation function gives a₁ = max(0, 0.9) = 0.9, which becomes one of the inputs supplied to the output neuron.

The second hidden neuron performs the same type of computation using its own parameters. Its pre-activation value is z₂ = w₂₁x₁ + w₂₂x₂ + b₂. Substituting the corresponding values produces z₂ = 0.4 × 1.0 − 0.2 × 2.0 + 0.1 = 0.1. Because this value is positive, the ReLU activation function returns a₂ = 0.1. Both hidden neurons therefore remain active during this particular forward execution.

The output neuron receives the hidden activation values a₁ and a₂. Suppose its weights are v₁ = 0.5 and v₂ = −0.4, with an output bias c = 0.2. The predicted output is calculated as ŷ = v₁a₁ + v₂a₂ + c. Substituting the hidden activations produces ŷ = 0.5 × 0.9 − 0.4 × 0.1 + 0.2 = 0.61. This prediction represents the result of the complete forward pass through the network.

The loss function measures the discrepancy between the prediction and the target. For this example, the half-squared error is defined as L = 0.5(ŷ − t)². The factor of one-half simplifies the derivative without changing the location of the minimum. Substituting the predicted output and target produces L = 0.5(0.61 − 1.0)² = 0.07605. This scalar value represents the objective that subsequent parameter updates attempt to minimize.

The backward pass begins by differentiating the loss with respect to the predicted output. For the selected loss function, the derivative is expressed as ∂L/∂ŷ = ŷ − t. Substituting the numerical values gives ∂L/∂ŷ = 0.61 − 1.0 = −0.39. This negative gradient indicates that a sufficiently small increase in the predicted output would reduce the loss while the target remains fixed.

The gradients of the output layer parameters are calculated by combining this upstream gradient with the local derivatives of the output transformation. Because the derivative of ŷ with respect to v₁ equals a₁, the corresponding weight gradient is ∂L/∂v₁ = −0.39 × 0.9 = −0.351. Similarly, the second output weight gradient is ∂L/∂v₂ = −0.39 × 0.1 = −0.039, while the output bias gradient is ∂L/∂c = −0.39.

After calculating the output parameter gradients, the backward pass determines how the hidden activations influence the loss. The derivative of the prediction with respect to a₁ equals v₁, while its derivative with respect to a₂ equals v₂. Applying the chain rule gives ∂L/∂a₁ = −0.39 × 0.5 = −0.195 and ∂L/∂a₂ = −0.39 × (−0.4) = 0.156. These values become the upstream gradients received by the hidden activation functions.

The ReLU derivative equals one for positive pre-activation values and zero for negative values, with zero commonly selected at the origin. Since both hidden pre-activation values are positive in this example, their local derivatives equal one. Consequently, the gradients with respect to the hidden pre-activation values are ∂L/∂z₁ = −0.195 and ∂L/∂z₂ = 0.156, allowing both hidden neurons to receive learning signals.

The gradients of the first hidden neuron\'s parameters are calculated using its pre-activation gradient and the original input features. Because ∂z₁/∂w₁₁ = x₁ and ∂z₁/∂w₁₂ = x₂, the corresponding gradients become ∂L/∂w₁₁ = −0.195 × 1.0 = −0.195 and ∂L/∂w₁₂ = −0.195 × 2.0 = −0.390. The bias gradient is ∂L/∂b₁ = −0.195 because the derivative of the pre-activation with respect to its bias equals one.

The second hidden neuron follows the same differentiation procedure using its own upstream gradient. Its weight gradients are ∂L/∂w₂₁ = 0.156 × 1.0 = 0.156 and ∂L/∂w₂₂ = 0.156 × 2.0 = 0.312. The corresponding bias gradient is ∂L/∂b₂ = 0.156. Although both hidden neurons receive identical input features, their gradients differ because their downstream weights establish different relationships with the final loss.

The backward pass can also calculate gradients with respect to the original input features. Because each input contributes to both hidden neurons, its gradient must include contributions from both computational paths. The resulting derivatives are ∂L/∂x₁ = −0.195 × 0.2 + 0.156 × 0.4 = 0.0234 and ∂L/∂x₂ = −0.195 × 0.3 + 0.156 × (−0.2) = −0.0897. This calculation illustrates the principle of gradient accumulation across shared dependencies.

Once all parameter gradients have been calculated, an optimization algorithm can perform parameter updates. For standard gradient descent, each parameter is updated by subtracting the product of the learning rate and its corresponding gradient. Assuming a learning rate of 0.1, the output weights become v₁ = 0.5351 and v₂ = −0.3961, while the output bias becomes c = 0.239. These changes follow the negative gradient direction of the original objective.

Applying the same update rule to the hidden layer produces new parameter values for both neurons. The first hidden neuron obtains w₁₁ = 0.2195, w₁₂ = 0.339, and b₁ = 0.1195. The second hidden neuron obtains w₂₁ = 0.3844, w₂₂ = −0.2312, and b₂ = 0.0844. All updates must use gradients calculated from the original parameter configuration to preserve consistency within the optimization step.

A second forward pass can now evaluate the effect of these updates. Using the updated parameters, the first hidden pre-activation becomes 1.017, while the second becomes 0.0064. Both values remain positive and therefore pass unchanged through ReLU. The updated prediction becomes approximately 0.78064, demonstrating that the parameter adjustments have moved the network output closer to the target value of 1.0.

The updated half-squared error is approximately 0.02406, compared with the original loss of 0.07605. This represents a reduction of approximately 68.4 percent for the selected training sample after one optimization step. Although this result demonstrates successful local optimization, it does not guarantee that every subsequent update will reduce the loss or that the network will generalize effectively to previously unseen data.

The numerical example also demonstrates why forward caches are essential in a manually implemented neural network. Hidden pre-activation values determine the local derivatives of ReLU, while hidden activations and original inputs are required for weight gradient calculations. Preserving these intermediate values allows backward operations to reuse the exact computational state established during forward execution without repeating unnecessary calculations.

Manual backpropagation provides an effective reference for validating software implementations of linear and activation layers. Developers can reproduce the same network using NumPy arrays and compare each forward output, parameter gradient, and updated value against the manually calculated results. Numerical gradient checking can provide an additional verification mechanism by comparing analytical derivatives with finite-difference approximations of the loss.

Ultimately, this example demonstrates that neural network learning emerges from a coordinated sequence of mathematically defined operations rather than an opaque computational mechanism. Forward propagation generates predictions, loss evaluation measures error, backward propagation calculates sensitivities, and optimization updates trainable parameters. Understanding these individual responsibilities establishes the practical foundation for implementing layer-level backpropagation, computation graph differentiation, gradient accumulation, and reliable neural network frameworks from scratch.

수동 역전파(Manual Backpropagation)는 신경망(Neural Network)이 기울기(Gradient)를 계산하고 예측 오차(Prediction Error)로부터 학습하는 방식을 이해하기 위한 실용적인 방법을 제공한다. 순전파 계산(Forward Computation)과 역전파 계산(Backward Computation)을 명시적으로 수행함으로써 개발자는 입력(Input), 가중치(Weight), 편향(Bias), 활성화 값(Activation Value), 손실값(Loss Value) 사이의 수학적 관계를 관찰할 수 있다. 이러한 접근 방식은 미분(Differentiation)의 이론적 원리를 실제 신경망 학습(Neural Network Training)에서 사용되는 계산 절차(Computational Procedure)와 연결한다.

신경망을 처음부터 구현(From Scratch)할 때 작은 수치 예제(Numerical Example)는 모든 중간 값(Intermediate Value)을 독립적으로 검사하고 검증할 수 있기 때문에 특히 유용하다. 제한된 수의 뉴런(Neuron)을 포함하는 신경망을 사용하면 개발자는 자동 미분(Automatic Differentiation)에 의존하지 않고 예측값을 계산하고, 손실을 평가하며, 기울기를 유도하고, 매개변수(Parameter)를 갱신할 수 있다. 동일한 수학적 원리(Mathematical Principle)는 이후 더욱 큰 아키텍처(Architecture)로 확장될 수 있다.

두 개의 입력 특징(Input Feature), 두 개의 은닉 뉴런(Hidden Neuron), 하나의 출력 뉴런(Output Neuron)을 포함하는 설명용 신경망을 고려해 보자. 은닉 뉴런은 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수(Activation Function)를 사용하며, 출력 뉴런은 회귀(Regression)에 적합한 선형 변환(Linear Transformation)을 수행한다. 신경망은 하나의 학습 샘플(Training Sample)을 처리하고, 예측 출력(Predicted Output)과 대응하는 목표값(Target Value) 사이의 차이를 측정하기 위해 제곱 오차 목적 함수(Squared Error Objective)를 사용한다.

입력 특징이 x₁ = 1.0 및 x₂ = 2.0이고, 목표 출력(Target Output)이 t = 1.0이라고 가정하자. 첫 번째 은닉 뉴런은 가중치 w₁₁ = 0.2 및 w₁₂ = 0.3과 편향 b₁ = 0.1을 사용한다. 두 번째 은닉 뉴런은 가중치 w₂₁ = 0.4 및 w₂₂ = −0.2와 편향 b₂ = 0.1을 사용한다. 의도적으로 선택된 이러한 수치 값(Numerical Value)은 다층 신경망(Multilayer Neural Network)의 본질적인 특성을 유지하면서 수동 계산(Manual Calculation)을 단순화한다.

순전파(Forward Pass)는 첫 번째 은닉 뉴런의 가중합(Weighted Sum)을 계산하는 것으로 시작된다. 해당 뉴런의 활성화 이전 값(Pre-activation Value)은 z₁ = w₁₁x₁ + w₁₂x₂ + b₁로 표현된다. 수치 값을 대입하면 z₁ = 0.2 × 1.0 + 0.3 × 2.0 + 0.1 = 0.9가 된다. ReLU 활성화 함수를 적용하면 a₁ = max(0, 0.9) = 0.9를 얻으며, 이 값은 출력 뉴런에 전달되는 입력값 중 하나가 된다.

두 번째 은닉 뉴런은 자체 매개변수를 사용하여 동일한 유형의 계산을 수행한다. 해당 뉴런의 활성화 이전 값은 z₂ = w₂₁x₁ + w₂₂x₂ + b₂로 표현된다. 대응하는 수치 값을 대입하면 z₂ = 0.4 × 1.0 − 0.2 × 2.0 + 0.1 = 0.1이 된다. 이 값은 양수이므로 ReLU 활성화 함수는 a₂ = 0.1을 반환한다. 따라서 이번 순전파 실행(Forward Execution)에서는 두 은닉 뉴런이 모두 활성화된 상태(Active State)를 유지한다.

출력 뉴런은 은닉 활성화 값(Hidden Activation Value) a₁과 a₂를 입력으로 전달받는다. 출력 뉴런의 가중치가 v₁ = 0.5 및 v₂ = −0.4이고, 출력 편향(Output Bias)이 c = 0.2라고 가정하자. 예측 출력은 ŷ = v₁a₁ + v₂a₂ + c로 계산된다. 은닉 활성화 값을 대입하면 ŷ = 0.5 × 0.9 − 0.4 × 0.1 + 0.2 = 0.61이 된다. 이러한 예측값은 신경망 전체를 통과하는 완전한 순전파의 결과를 나타낸다.

손실 함수(Loss Function)는 예측값과 목표값 사이의 불일치(Discrepancy)를 측정한다. 이 예제에서 절반 제곱 오차(Half-squared Error)는 L = 0.5(ŷ − t)²으로 정의된다. 1/2이라는 계수(Factor)는 최솟값(Minimum)의 위치를 변경하지 않으면서 도함수(Derivative)를 단순화한다. 예측 출력과 목표값을 대입하면 L = 0.5(0.61 − 1.0)² = 0.07605가 된다. 이러한 스칼라 값(Scalar Value)은 이후 매개변수 갱신(Parameter Update)을 통해 최소화하고자 하는 목적 함수의 값을 나타낸다.

역전파(Backward Pass)는 예측 출력에 대해 손실을 미분하는 것으로 시작된다. 선택된 손실 함수에 대한 도함수는 ∂L/∂ŷ = ŷ − t로 표현된다. 수치 값을 대입하면 ∂L/∂ŷ = 0.61 − 1.0 = −0.39가 된다. 이러한 음의 기울기(Negative Gradient)는 목표값이 고정된 상태에서 예측 출력이 충분히 작은 범위 내에서 증가하면 손실이 감소한다는 것을 의미한다.

출력 계층(Output Layer)의 매개변수 기울기(Parameter Gradient)는 이러한 상류 기울기(Upstream Gradient)와 출력 변환(Output Transformation)의 국소 도함수(Local Derivative)를 결합하여 계산된다. v₁에 대한 ŷ의 도함수는 a₁과 같으므로 대응하는 가중치 기울기(Weight Gradient)는 ∂L/∂v₁ = −0.39 × 0.9 = −0.351이 된다. 마찬가지로 두 번째 출력 가중치 기울기는 ∂L/∂v₂ = −0.39 × 0.1 = −0.039이며, 출력 편향 기울기(Output Bias Gradient)는 ∂L/∂c = −0.39가 된다.

출력 매개변수 기울기를 계산한 이후 역전파는 은닉 활성화 값이 손실에 어떠한 영향을 미치는지를 결정한다. a₁에 대한 예측값의 도함수는 v₁과 같으며, a₂에 대한 도함수는 v₂와 같다. 연쇄 법칙(Chain Rule)을 적용하면 ∂L/∂a₁ = −0.39 × 0.5 = −0.195 및 ∂L/∂a₂ = −0.39 × (−0.4) = 0.156을 얻는다. 이러한 값은 은닉 활성화 함수(Hidden Activation Function)가 전달받는 상류 기울기가 된다.

ReLU 도함수(ReLU Derivative)는 양의 활성화 이전 값에 대해 1이고, 음의 값에 대해서는 0이며, 원점에서는 일반적으로 0으로 선택된다. 이 예제에서는 두 은닉 뉴런의 활성화 이전 값이 모두 양수이므로 각각의 국소 도함수는 1이 된다. 따라서 은닉 활성화 이전 값에 대한 기울기는 ∂L/∂z₁ = −0.195 및 ∂L/∂z₂ = 0.156이 되며, 두 은닉 뉴런 모두 학습 신호(Learning Signal)를 전달받을 수 있다.

첫 번째 은닉 뉴런의 매개변수 기울기는 해당 뉴런의 활성화 이전 기울기(Pre-activation Gradient)와 원래 입력 특징(Original Input Feature)을 사용하여 계산된다. ∂z₁/∂w₁₁ = x₁이고 ∂z₁/∂w₁₂ = x₂이므로 대응하는 기울기는 ∂L/∂w₁₁ = −0.195 × 1.0 = −0.195 및 ∂L/∂w₁₂ = −0.195 × 2.0 = −0.390이 된다. 편향에 대한 활성화 이전 값의 도함수는 1이므로 편향 기울기(Bias Gradient)는 ∂L/∂b₁ = −0.195가 된다.

두 번째 은닉 뉴런은 자체 상류 기울기를 사용하여 동일한 미분 절차(Differentiation Procedure)를 따른다. 해당 뉴런의 가중치 기울기는 ∂L/∂w₂₁ = 0.156 × 1.0 = 0.156 및 ∂L/∂w₂₂ = 0.156 × 2.0 = 0.312이다. 대응하는 편향 기울기는 ∂L/∂b₂ = 0.156이다. 두 은닉 뉴런이 동일한 입력 특징을 전달받더라도 하류 가중치(Downstream Weight)가 최종 손실(Final Loss)과 서로 다른 관계를 형성하기 때문에 각각의 기울기는 서로 다르게 나타난다.

역전파는 원래 입력 특징에 대한 기울기도 계산할 수 있다. 각각의 입력이 두 은닉 뉴런에 모두 기여하므로 입력 기울기(Input Gradient)는 두 계산 경로(Computational Path)에서 발생하는 기여분(Contribution)을 모두 포함해야 한다. 결과로 얻어지는 도함수는 ∂L/∂x₁ = −0.195 × 0.2 + 0.156 × 0.4 = 0.0234 및 ∂L/∂x₂ = −0.195 × 0.3 + 0.156 × (−0.2) = −0.0897이다. 이러한 계산은 공유 의존 관계(Shared Dependency)에 걸쳐 이루어지는 기울기 누적(Gradient Accumulation)의 원리를 보여준다.

모든 매개변수 기울기가 계산되면 최적화 알고리즘(Optimization Algorithm)이 매개변수 갱신을 수행할 수 있다. 표준 경사 하강법(Standard Gradient Descent)에서는 각각의 매개변수에서 학습률(Learning Rate)과 대응하는 기울기의 곱을 빼는 방식으로 매개변수를 갱신한다. 학습률을 0.1로 가정하면 출력 가중치는 v₁ = 0.5351 및 v₂ = −0.3961이 되며, 출력 편향은 c = 0.239가 된다. 이러한 변화는 원래 목적 함수의 음의 기울기 방향(Negative Gradient Direction)을 따른다.

동일한 갱신 규칙(Update Rule)을 은닉 계층(Hidden Layer)에 적용하면 두 뉴런에 대한 새로운 매개변수 값을 얻을 수 있다. 첫 번째 은닉 뉴런은 w₁₁ = 0.2195, w₁₂ = 0.339, b₁ = 0.1195를 얻는다. 두 번째 은닉 뉴런은 w₂₁ = 0.3844, w₂₂ = −0.2312, b₂ = 0.0844를 얻는다. 최적화 단계(Optimization Step) 내부의 일관성(Consistency)을 유지하기 위해 모든 매개변수 갱신은 원래 매개변수 구성(Original Parameter Configuration)에서 계산된 기울기를 사용해야 한다.

이제 두 번째 순전파(Second Forward Pass)를 수행하여 이러한 매개변수 갱신의 효과를 평가할 수 있다. 갱신된 매개변수(Updated Parameter)를 사용하면 첫 번째 은닉 뉴런의 활성화 이전 값은 1.017이 되고, 두 번째 은닉 뉴런의 활성화 이전 값은 0.0064가 된다. 두 값 모두 양수이므로 ReLU를 통해 변경되지 않고 전달된다. 갱신된 예측값(Updated Prediction)은 약 0.78064가 되며, 이는 매개변수 조정(Parameter Adjustment)을 통해 신경망의 출력이 목표값인 1.0에 더욱 가까워졌음을 보여준다.

갱신된 절반 제곱 오차는 약 0.02406이며, 기존 손실값(Original Loss)인 0.07605와 비교할 수 있다. 이는 한 번의 최적화 단계 이후 선택된 학습 샘플에 대해 손실이 약 68.4% 감소했음을 나타낸다. 이러한 결과는 성공적인 국소 최적화(Local Optimization)를 보여주지만, 이후의 모든 매개변수 갱신에서 손실이 감소하거나 신경망이 이전에 관찰하지 않은 데이터(Unseen Data)에 대해 효과적인 일반화(Generalization) 성능을 제공한다는 것을 보장하지는 않는다.

이러한 수치 예제는 수동으로 구현된 신경망(Manually Implemented Neural Network)에서 순전파 캐시(Forward Cache)가 필수적인 이유도 보여준다. 은닉 뉴런의 활성화 이전 값은 ReLU의 국소 도함수를 결정하며, 은닉 활성화 값과 원래 입력값은 가중치 기울기 계산에 필요하다. 이러한 중간 값을 보존하면 역전파 연산(Backward Operation)이 불필요한 계산을 반복하지 않고도 순전파 실행 과정에서 확립된 정확한 계산 상태(Computational State)를 재사용할 수 있다.

수동 역전파는 선형 계층(Linear Layer)과 활성화 계층(Activation Layer)의 소프트웨어 구현(Software Implementation)을 검증하기 위한 효과적인 참조 기준(Reference)을 제공한다. 개발자는 NumPy 배열(NumPy Array)을 사용하여 동일한 신경망을 재현하고, 각각의 순전파 출력(Forward Output), 매개변수 기울기, 갱신된 값을 수동으로 계산한 결과와 비교할 수 있다. 수치적 기울기 검증(Numerical Gradient Checking)은 해석적 도함수(Analytical Derivative)와 손실의 유한 차분 근사(Finite-difference Approximation)를 비교함으로써 추가적인 검증 메커니즘(Verification Mechanism)을 제공할 수 있다.

궁극적으로 이러한 예제는 신경망 학습이 불투명한 계산 메커니즘(Opaque Computational Mechanism)이 아니라 수학적으로 정의된 일련의 연산이 상호 협력하는 과정에서 이루어진다는 것을 보여준다. 순방향 전파(Forward Propagation)는 예측값을 생성하고, 손실 평가(Loss Evaluation)는 오차를 측정하며, 역방향 전파(Backward Propagation)는 민감도(Sensitivity)를 계산하고, 최적화(Optimization)는 학습 가능한 매개변수(Trainable Parameter)를 갱신한다. 이러한 개별 역할을 이해하는 것은 계층 수준 역전파(Layer-level Backpropagation), 계산 그래프 미분(Computation Graph Differentiation), 기울기 누적, 신뢰할 수 있는 신경망 프레임워크(Neural Network Framework)를 처음부터 구현하기 위한 실용적인 기반(Practical Foundation)을 확립한다.

## 03.04 Backprop for Linear Layer [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Backpropagation through a linear layer is one of the fundamental computational operations required to implement neural networks from scratch. A linear layer transforms input features through matrix multiplication and bias addition, while its backward operation determines how the loss depends on the inputs and trainable parameters. Understanding these derivative relationships establishes the foundation for implementing fully connected neural networks.

A linear layer, also commonly referred to as a dense or fully connected layer, performs an affine transformation of its input. Although the term linear layer is widely used, the inclusion of a bias makes the complete transformation affine rather than strictly linear. During training, the weights and biases are adjusted according to gradients calculated through backpropagation, allowing the layer to learn useful transformations of its input features.

Consider a batch of input samples represented by a matrix X with dimensions B × D, where B denotes the batch size and D denotes the number of input features. The weight matrix W has dimensions D × H, where H represents the number of output features. The bias vector b contains H elements. The forward operation is expressed as Z = XW + b, producing an output matrix Z with dimensions B × H.

During forward execution, matrix multiplication combines the input features with the corresponding weights, while broadcasting adds the bias vector to every sample in the batch. The resulting output represents the pre-activation values supplied to subsequent computational operations. To support backward execution, the layer must preserve the original input matrix and ensure that the corresponding weight values remain available.

The backward pass begins when the linear layer receives an upstream gradient from the subsequent operation. This gradient represents the derivative of the final scalar loss L with respect to the output matrix Z and is commonly denoted by G = ∂L/∂Z. Because every element of Z contributes a corresponding derivative, the upstream gradient has the same dimensions as the output matrix, namely B × H.

The responsibility of the backward operation is to calculate three distinct gradients: the weight gradient, the bias gradient, and the input gradient. The weight and bias gradients provide the information required to update trainable parameters, while the input gradient communicates derivative information to preceding layers. All three gradients can be derived directly from the forward transformation using the chain rule of differentiation.

To derive the weight gradient, consider an individual output element Zᵢⱼ, where i identifies a training sample and j identifies an output feature. This element is calculated by summing the products of input features and corresponding weights before adding the bias bⱼ. The partial derivative of Zᵢⱼ with respect to a particular weight Wₖⱼ is therefore equal to the corresponding input element Xᵢₖ.

Because the same weight matrix is shared across every sample in the batch, the gradient of a particular weight must include contributions from all samples. Each contribution is obtained by multiplying the corresponding upstream gradient by the associated input feature. Summing these products across the batch dimension produces the complete derivative of the scalar loss with respect to that weight.

The individual weight derivatives can be expressed compactly through matrix multiplication as ∂L/∂W = XᵀG. The transpose of the input matrix has dimensions D × B, while the upstream gradient has dimensions B × H. Their multiplication produces a matrix with dimensions D × H, matching the original weight matrix. This dimensional consistency is essential for correctly storing and applying parameter gradients.

The bias gradient follows from the additive relationship between the bias vector and the output matrix. Because each output feature receives its corresponding bias value independently of the input features, the local derivative with respect to that bias equals one. Consequently, the bias gradient is calculated by summing the upstream gradient across the batch dimension, producing a vector containing H elements.

Bias gradient calculation also illustrates the relationship between broadcasting during forward execution and reduction during backward execution. A single bias value is effectively reused across multiple samples when it is added to the output matrix. During differentiation, the contributions associated with these repeated uses must be accumulated. Summation therefore reverses the expansion introduced by the original broadcasting operation.

The input gradient determines how changes in the original input features influence the final loss. Each input feature may contribute to multiple output features through different weights. Applying the multivariable chain rule requires summing the derivative contributions associated with all relevant output features. This calculation ensures that the input gradient captures the complete influence of the linear transformation.

In matrix notation, the input gradient is expressed as ∂L/∂X = GWᵀ. The upstream gradient has dimensions B × H, while the transposed weight matrix has dimensions H × D. Their multiplication produces a matrix with dimensions B × D, matching the original input matrix. The resulting gradient can therefore be returned directly to the preceding layer without introducing incompatible tensor dimensions.

The three backward expressions can also be derived systematically using matrix differentials. For the forward transformation Z = XW + b, an infinitesimal change in the output results from changes in the input, weights, and bias. The differential can be expressed as dZ = dXW + XdW + db, where the bias differential is broadcast across the batch dimension in the same manner as the original forward operation.

By expressing the differential of the scalar loss as the Frobenius inner product between G and dZ, the contributions associated with each variable can be separated. Rearranging the resulting matrix expressions yields XᵀG for the weight gradient, GWᵀ for the input gradient, and a batch-wise summation of G for the bias gradient. This derivation generalizes the element-wise chain rule to matrix-valued computations.

Consider a numerical example in which a single input sample is represented by X = [1, 2], and the weight matrix contains the rows [0.2, 0.4] and [0.3, −0.2]. With a bias vector b = [0.1, 0.1], the forward transformation produces Z = [0.9, 0.1]. This configuration represents a linear layer containing two input features and two output features, consistent with the hidden transformation in the preceding manual backpropagation example.

Suppose the upstream gradient received by this layer is G = [−0.195, 0.156]. Multiplying the transposed input matrix by G produces a weight gradient matrix containing the rows [−0.195, 0.156] and [−0.390, 0.312]. Because the example contains only one sample, the bias gradient is identical to the upstream gradient. These results demonstrate how individual derivative contributions are organized within matrix-based computations.

The input gradient is calculated by multiplying G by the transpose of the original weight matrix. This operation produces the vector [0.0234, −0.0897], which represents the sensitivity of the final loss to the two original input features. Although the inputs themselves are not trainable parameters in this example, their gradients remain essential when the linear layer is positioned after another differentiable computational module.

Implementing these calculations with NumPy requires only a small collection of matrix operations. The weight gradient can be computed using X.T @ G, the bias gradient using np.sum(G, axis=0), and the input gradient using G @ W\\.T. These vectorized operations eliminate the need for explicit loops over individual samples and features, improving computational efficiency while maintaining a direct correspondence with the mathematical derivation.

A reusable linear layer should expose consistent forward and backward interfaces. The forward method receives an input matrix, stores the necessary intermediate values, and returns the transformed output. The backward method receives the upstream gradient, calculates the parameter gradients, and returns the input gradient. This separation enables the layer to participate in sequential models and more general computation graphs without depending on their internal structures.

Gradient scaling requires particular attention when processing batches of training samples. If the loss function calculates a mean across the batch, its backward operation should incorporate the corresponding normalization factor into the upstream gradient. The linear layer should not independently divide its parameter gradients by the batch size again, because redundant normalization would incorrectly reduce gradient magnitudes and alter the effective optimization behavior.

Parameter gradients must also be managed consistently when a layer is reused or when gradients are intentionally accumulated across multiple training batches. In these situations, newly calculated weight and bias gradients should be added to existing gradient buffers rather than unconditionally replacing them. A separate gradient-resetting mechanism should clear accumulated values before an independent optimization cycle begins.

The backward operation should never modify the weight matrix before calculating the input gradient. All derivative calculations must correspond to the parameter values used during the associated forward pass. Updating the weights prematurely would introduce an inconsistency between the forward computational state and the backward derivative calculations. Parameter updates should therefore remain the responsibility of a separate optimizer.

Reliable implementation requires verifying tensor dimensions, broadcasting behavior, gradient accumulation, and numerical accuracy. Gradient checking can compare analytically calculated derivatives against finite-difference approximations obtained by perturbing individual weights, biases, or input elements. Testing with different batch sizes and feature dimensions helps identify incorrect transpositions, reduction axes, and unintended assumptions about input shapes.

Ultimately, backpropagation through a linear layer demonstrates how elementary matrix operations implement the chain rule within a trainable computational module. The weight gradient captures parameter sensitivity, the bias gradient accumulates contributions from broadcast additions, and the input gradient propagates learning information backward. Mastering these operations provides the practical foundation for implementing multilayer networks, activation-layer backpropagation, and extensible neural network frameworks from scratch.

선형 계층을 통한 역전파(Backpropagation through a Linear Layer)는 신경망(Neural Network)을 처음부터 구현(From Scratch)하는 데 필요한 기본적인 계산 연산(Computational Operation) 중 하나이다. 선형 계층(Linear Layer)은 행렬 곱셈(Matrix Multiplication)과 편향 덧셈(Bias Addition)을 통해 입력 특징(Input Feature)을 변환하며, 역전파 연산(Backward Operation)은 손실(Loss)이 입력과 학습 가능한 매개변수(Trainable Parameter)에 어떻게 의존하는지를 결정한다. 이러한 미분 관계(Derivative Relationship)를 이해하는 것은 완전 연결 신경망(Fully Connected Neural Network)을 구현하기 위한 기반을 확립한다.

밀집 계층(Dense Layer) 또는 완전 연결 계층(Fully Connected Layer)이라고도 불리는 선형 계층은 입력에 대한 아핀 변환(Affine Transformation)을 수행한다. 선형 계층이라는 용어가 널리 사용되지만, 편향(Bias)이 포함되므로 전체 변환은 엄밀한 의미의 선형 변환(Linear Transformation)이 아니라 아핀 변환에 해당한다. 학습 과정에서 가중치(Weight)와 편향은 역전파를 통해 계산된 기울기(Gradient)에 따라 조정되며, 이를 통해 계층은 입력 특징에 대한 유용한 변환을 학습할 수 있다.

B × D 차원을 가진 행렬 X로 표현되는 입력 샘플 배치(Batch of Input Samples)를 고려해 보자. 여기서 B는 배치 크기(Batch Size)를 나타내고, D는 입력 특징의 수를 나타낸다. 가중치 행렬(Weight Matrix) W는 D × H 차원을 가지며, H는 출력 특징(Output Feature)의 수를 나타낸다. 편향 벡터(Bias Vector) b는 H개의 요소를 포함한다. 순전파 연산(Forward Operation)은 Z = XW + b로 표현되며, B × H 차원을 가진 출력 행렬(Output Matrix) Z를 생성한다.

순전파 실행(Forward Execution) 과정에서 행렬 곱셈은 입력 특징과 대응하는 가중치를 결합하며, 브로드캐스팅(Broadcasting)은 배치 내부의 모든 샘플에 편향 벡터를 더한다. 결과로 얻어진 출력은 이후 계산 연산에 전달되는 활성화 이전 값(Pre-activation Value)을 나타낸다. 역전파 실행(Backward Execution)을 지원하기 위해 계층은 원래 입력 행렬(Original Input Matrix)을 보존하고, 이에 대응하는 가중치 값을 사용할 수 있는 상태로 유지해야 한다.

역전파(Backward Pass)는 선형 계층이 후속 연산(Subsequent Operation)으로부터 상류 기울기(Upstream Gradient)를 전달받을 때 시작된다. 이러한 기울기는 출력 행렬 Z에 대한 최종 스칼라 손실(Final Scalar Loss) L의 도함수(Derivative)를 나타내며, 일반적으로 G = ∂L/∂Z로 표기된다. Z의 모든 요소는 각각에 대응하는 도함수를 가지므로 상류 기울기는 출력 행렬과 동일한 B × H 차원을 가진다.

역전파 연산의 역할은 가중치 기울기(Weight Gradient), 편향 기울기(Bias Gradient), 입력 기울기(Input Gradient)라는 세 가지 서로 다른 기울기를 계산하는 것이다. 가중치 기울기와 편향 기울기는 학습 가능한 매개변수를 갱신하는 데 필요한 정보를 제공하며, 입력 기울기는 이전 계층(Preceding Layer)에 미분 정보(Derivative Information)를 전달한다. 이러한 세 가지 기울기는 모두 미분의 연쇄 법칙(Chain Rule of Differentiation)을 사용하여 순전파 변환으로부터 직접 유도할 수 있다.

가중치 기울기를 유도하기 위해 개별 출력 요소(Output Element) Zᵢⱼ를 고려해 보자. 여기서 i는 학습 샘플(Training Sample)을 식별하고, j는 출력 특징을 식별한다. 이러한 요소는 입력 특징과 대응하는 가중치의 곱을 모두 합산한 후 편향 bⱼ를 더하여 계산된다. 따라서 특정 가중치 Wₖⱼ에 대한 Zᵢⱼ의 편도함수(Partial Derivative)는 대응하는 입력 요소(Input Element) Xᵢₖ와 같다.

동일한 가중치 행렬이 배치 내부의 모든 샘플에 걸쳐 공유되므로 특정 가중치의 기울기는 모든 샘플에서 발생하는 기여분(Contribution)을 포함해야 한다. 각각의 기여분은 대응하는 상류 기울기와 관련 입력 특징을 곱하여 얻을 수 있다. 이러한 곱을 배치 차원(Batch Dimension)에 걸쳐 합산하면 해당 가중치에 대한 스칼라 손실의 전체 도함수(Complete Derivative)를 얻을 수 있다.

개별 가중치 도함수(Weight Derivative)는 행렬 곱셈을 통해 ∂L/∂W = XᵀG라는 간결한 형태로 표현할 수 있다. 입력 행렬의 전치 행렬(Transpose Matrix)은 D × B 차원을 가지며, 상류 기울기는 B × H 차원을 가진다. 두 행렬을 곱하면 원래 가중치 행렬과 동일한 D × H 차원의 행렬이 생성된다. 이러한 차원 일관성(Dimensional Consistency)은 매개변수 기울기를 정확하게 저장하고 적용하는 데 필수적이다.

편향 기울기는 편향 벡터와 출력 행렬 사이의 가산 관계(Additive Relationship)로부터 유도된다. 각 출력 특징은 입력 특징과 독립적으로 대응하는 편향 값을 전달받으므로 해당 편향에 대한 국소 도함수(Local Derivative)는 1과 같다. 따라서 편향 기울기는 배치 차원에 걸쳐 상류 기울기를 합산하는 방식으로 계산되며, H개의 요소를 포함하는 벡터를 생성한다.

편향 기울기 계산은 순전파 실행 과정의 브로드캐스팅과 역전파 실행 과정의 축소 연산(Reduction Operation) 사이의 관계도 보여준다. 하나의 편향 값은 출력 행렬에 더해질 때 여러 샘플에 걸쳐 실질적으로 재사용된다. 미분 과정에서는 이러한 반복적인 사용과 관련된 기여분을 모두 누적해야 한다. 따라서 합산 연산(Summation Operation)은 원래의 브로드캐스팅 연산(Broadcasting Operation)으로 도입된 확장(Expansion)을 역방향으로 처리한다.

입력 기울기는 원래 입력 특징의 변화가 최종 손실에 어떠한 영향을 미치는지를 결정한다. 각각의 입력 특징은 서로 다른 가중치를 통해 여러 출력 특징에 기여할 수 있다. 다변수 연쇄 법칙(Multivariable Chain Rule)을 적용하려면 모든 관련 출력 특징에서 발생하는 미분 기여분(Derivative Contribution)을 합산해야 한다. 이러한 계산은 입력 기울기가 선형 변환의 전체적인 영향(Complete Influence)을 반영하도록 보장한다.

행렬 표기법(Matrix Notation)에서 입력 기울기는 ∂L/∂X = GWᵀ로 표현된다. 상류 기울기는 B × H 차원을 가지며, 전치된 가중치 행렬(Transposed Weight Matrix)은 H × D 차원을 가진다. 두 행렬을 곱하면 원래 입력 행렬과 동일한 B × D 차원의 행렬이 생성된다. 따라서 결과로 얻어진 기울기는 호환되지 않는 텐서 차원(Incompatible Tensor Dimension)을 발생시키지 않고 이전 계층에 직접 반환될 수 있다.

세 가지 역전파 표현식(Backward Expression)은 행렬 미분(Matrix Differential)을 사용하여 체계적으로 유도할 수도 있다. 순전파 변환 Z = XW + b에서 출력의 무한소 변화(Infinitesimal Change)는 입력, 가중치, 편향의 변화로부터 발생한다. 미분형(Differential)은 dZ = dXW + XdW + db로 표현할 수 있으며, 여기서 편향 미분형(Bias Differential)은 원래 순전파 연산과 동일한 방식으로 배치 차원에 걸쳐 브로드캐스팅된다.

스칼라 손실의 미분형을 G와 dZ 사이의 프로베니우스 내적(Frobenius Inner Product)으로 표현하면 각각의 변수와 관련된 기여분을 분리할 수 있다. 결과로 얻어진 행렬 표현식(Matrix Expression)을 재배열하면 가중치 기울기에 대한 XᵀG, 입력 기울기에 대한 GWᵀ, 편향 기울기에 대한 G의 배치 방향 합산(Batch-wise Summation)을 얻을 수 있다. 이러한 유도 과정(Derivation)은 요소별 연쇄 법칙(Element-wise Chain Rule)을 행렬값 계산(Matrix-valued Computation)으로 일반화한다.

단일 입력 샘플(Single Input Sample)이 X = [1, 2]로 표현되고, 가중치 행렬이 [0.2, 0.4]와 [0.3, −0.2]라는 두 개의 행으로 구성되는 수치 예제(Numerical Example)를 고려해 보자. 편향 벡터가 b = [0.1, 0.1]인 경우 순전파 변환은 Z = [0.9, 0.1]을 생성한다. 이러한 구성은 두 개의 입력 특징과 두 개의 출력 특징을 포함하는 선형 계층을 나타내며, 앞서 설명한 수동 역전파 예제(Manual Backpropagation Example)의 은닉 변환(Hidden Transformation)과 일치한다.

해당 계층이 전달받은 상류 기울기가 G = [−0.195, 0.156]이라고 가정하자. 전치된 입력 행렬(Transposed Input Matrix)과 G를 곱하면 [−0.195, 0.156]과 [−0.390, 0.312]라는 두 개의 행을 포함하는 가중치 기울기 행렬(Weight Gradient Matrix)이 생성된다. 이 예제는 하나의 샘플만 포함하므로 편향 기울기는 상류 기울기와 동일하다. 이러한 결과는 개별 미분 기여분이 행렬 기반 계산(Matrix-based Computation) 내부에서 어떻게 구성되는지를 보여준다.

입력 기울기는 G와 원래 가중치 행렬의 전치 행렬을 곱하여 계산된다. 이러한 연산은 [0.0234, −0.0897]이라는 벡터를 생성하며, 이는 두 개의 원래 입력 특징에 대한 최종 손실의 민감도(Sensitivity)를 나타낸다. 이 예제에서 입력 자체는 학습 가능한 매개변수가 아니지만, 선형 계층이 다른 미분 가능한 계산 모듈(Differentiable Computational Module) 이후에 위치하는 경우 입력 기울기는 여전히 필수적이다.

NumPy를 사용하여 이러한 계산을 구현하는 데에는 소수의 행렬 연산(Matrix Operation)만 필요하다. 가중치 기울기는 \`X.T @ G\`를 사용하여 계산할 수 있으며, 편향 기울기는 \`np.sum(G, axis=0)\`을 사용하고, 입력 기울기는 \`G @ W.T\`를 사용하여 계산할 수 있다. 이러한 벡터화 연산(Vectorized Operation)은 개별 샘플과 특징에 대한 명시적 반복문(Explicit Loop)의 필요성을 제거하여 수학적 유도 과정과 직접적인 대응 관계를 유지하면서 계산 효율성(Computational Efficiency)을 향상시킨다.

재사용 가능한 선형 계층(Reusable Linear Layer)은 일관된 순전파 인터페이스(Forward Interface)와 역전파 인터페이스(Backward Interface)를 제공해야 한다. 순전파 메서드(Forward Method)는 입력 행렬을 전달받아 필요한 중간 값(Intermediate Value)을 저장하고 변환된 출력(Transformed Output)을 반환한다. 역전파 메서드(Backward Method)는 상류 기울기를 전달받아 매개변수 기울기(Parameter Gradient)를 계산하고 입력 기울기를 반환한다. 이러한 분리(Separation)는 계층이 내부 구조에 의존하지 않고 순차 모델(Sequential Model)과 더욱 일반적인 계산 그래프(Computation Graph)에 참여할 수 있도록 한다.

학습 샘플의 배치를 처리할 때는 기울기 스케일링(Gradient Scaling)에 특별한 주의를 기울여야 한다. 손실 함수(Loss Function)가 배치 전체에 대한 평균(Mean)을 계산하는 경우, 해당 손실 함수의 역전파 연산은 대응하는 정규화 계수(Normalization Factor)를 상류 기울기에 반영해야 한다. 선형 계층은 자체 매개변수 기울기를 배치 크기로 다시 나누어서는 안 된다. 중복 정규화(Redundant Normalization)는 기울기 크기(Gradient Magnitude)를 잘못 감소시키고 실질적인 최적화 동작(Optimization Behavior)을 변경하기 때문이다.

계층이 재사용되거나 여러 학습 배치(Training Batch)에 걸쳐 기울기를 의도적으로 누적하는 경우에도 매개변수 기울기는 일관되게 관리되어야 한다. 이러한 상황에서는 새롭게 계산된 가중치 기울기와 편향 기울기로 기존 기울기 버퍼(Gradient Buffer)를 무조건 덮어쓰는 대신, 기존 값에 새로운 기울기를 더해야 한다. 독립적인 최적화 주기(Optimization Cycle)가 시작되기 전에는 별도의 기울기 초기화 메커니즘(Gradient-resetting Mechanism)을 통해 누적된 값을 초기화해야 한다.

역전파 연산은 입력 기울기를 계산하기 전에 가중치 행렬을 변경해서는 안 된다. 모든 미분 계산(Derivative Calculation)은 대응하는 순전파 과정에서 사용된 매개변수 값(Parameter Value)과 일치해야 한다. 가중치를 조기에 갱신하면 순전파 계산 상태(Forward Computational State)와 역전파 미분 계산(Backward Derivative Calculation) 사이에 불일치(Inconsistency)가 발생한다. 따라서 매개변수 갱신(Parameter Update)은 별도의 최적화기(Optimizer)가 담당해야 한다.

신뢰할 수 있는 구현(Reliable Implementation)을 위해서는 텐서 차원(Tensor Dimension), 브로드캐스팅 동작(Broadcasting Behavior), 기울기 누적(Gradient Accumulation), 수치적 정확성(Numerical Accuracy)을 검증해야 한다. 기울기 검증(Gradient Checking)은 개별 가중치, 편향 또는 입력 요소에 섭동(Perturbation)을 가하여 얻은 유한 차분 근사(Finite-difference Approximation)와 해석적으로 계산된 도함수(Analytically Calculated Derivative)를 비교할 수 있다. 서로 다른 배치 크기와 특징 차원(Feature Dimension)을 사용한 테스트는 잘못된 전치 연산(Transposition), 축소 연산 축(Reduction Axis), 입력 형상(Input Shape)에 대한 의도하지 않은 가정을 식별하는 데 도움이 된다.

궁극적으로 선형 계층을 통한 역전파는 기본적인 행렬 연산(Elementary Matrix Operation)이 학습 가능한 계산 모듈(Trainable Computational Module) 내부에서 연쇄 법칙을 어떻게 구현하는지를 보여준다. 가중치 기울기는 매개변수 민감도(Parameter Sensitivity)를 나타내고, 편향 기울기는 브로드캐스팅된 덧셈 연산(Broadcast Addition)의 기여분을 누적하며, 입력 기울기는 학습 정보(Learning Information)를 역방향으로 전달한다. 이러한 연산을 숙달하는 것은 다층 신경망(Multilayer Neural Network), 활성화 계층 역전파(Activation-layer Backpropagation), 확장 가능한 신경망 프레임워크(Extensible Neural Network Framework)를 처음부터 구현하기 위한 실용적인 기반(Practical Foundation)을 제공한다.

## 03.05 Backprop for Activation Functions [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Backpropagation through activation functions is an essential component of neural network learning because activation functions determine how signals and gradients propagate between successive layers. While linear layers perform weighted transformations of input features, activation functions introduce nonlinear behavior. Their backward operations calculate how changes in pre-activation values influence the final loss through these nonlinear transformations.

When implementing neural networks from scratch, each activation function must provide both a forward transformation and a corresponding backward computation. The forward operation determines the activation output, while the backward operation combines the incoming gradient with the local derivative of the activation function. This relationship allows nonlinear computational modules to participate in gradient-based optimization.

Consider an activation function represented by A = f(Z), where Z denotes the pre-activation values generated by a preceding linear layer and A denotes the resulting activation values. During backward execution, the activation layer receives an upstream gradient G = ∂L/∂A, representing the sensitivity of the final loss to its output. Its responsibility is to calculate the corresponding gradient with respect to Z.

For an element-wise activation function, the chain rule produces the expression ∂L/∂Z = G ⊙ f′(Z), where the symbol ⊙ represents element-wise multiplication. Each element of the upstream gradient is multiplied by the local derivative associated with the corresponding pre-activation value. The resulting gradient preserves the original tensor dimensions and can be transferred directly to the preceding computational layer.

Unlike linear layers, most conventional activation functions do not contain trainable weights or biases. Their backward operations therefore focus primarily on calculating input gradients rather than parameter gradients. However, activation functions with learnable coefficients require additional derivative calculations. This distinction influences the design of activation modules within a reusable neural network framework.

The Rectified Linear Unit, commonly referred to as ReLU, is one of the most widely used activation functions in neural networks. Its forward transformation is defined as f(z) = max(0, z), which preserves positive input values and replaces negative values with zero. This simple transformation introduces nonlinearity while maintaining computational efficiency during both forward and backward execution.

The derivative of ReLU equals one when its input is positive and zero when its input is negative. At zero, the function is not differentiable, so implementations commonly select a derivative value of zero. During backpropagation, positive pre-activation values allow incoming gradients to pass unchanged, while negative pre-activation values suppress their corresponding gradient contributions.

A NumPy implementation of ReLU backpropagation can construct a Boolean mask from the original input using the expression Z \> 0. Multiplying the upstream gradient by this mask produces the input gradient. Because the derivative depends only on whether each pre-activation value is positive, storing the Boolean mask during forward execution can reduce memory requirements compared with preserving a complete floating-point input tensor.

Although ReLU provides efficient gradient propagation through active neurons, it can produce a condition commonly known as the dying ReLU problem. When a neuron consistently receives negative pre-activation values, its local derivative remains zero, preventing gradient-based updates through that activation. Poor parameter initialization or excessively large learning rates can increase the likelihood of neurons becoming persistently inactive.

Leaky ReLU addresses this limitation by introducing a small nonzero slope for negative input values. Its forward transformation preserves positive inputs and multiplies negative inputs by a coefficient α, commonly selected as a small positive constant. The corresponding derivative equals one for positive inputs and α for negative inputs, allowing a reduced but nonzero gradient to propagate through the negative region.

Parametric ReLU extends this concept by treating the negative-region coefficient as a trainable parameter. Its backward operation must calculate both the input gradient and the gradient associated with the learnable coefficient. For negative pre-activation values, the coefficient gradient is obtained by multiplying the upstream gradient by the original input and summing across the dimensions over which the coefficient is shared.

The sigmoid activation function maps real-valued inputs into the interval between zero and one. Its forward transformation is defined as σ(z) = 1/(1 + exp(−z)). Historically, sigmoid functions were widely used in hidden layers, while modern neural networks frequently employ them in binary classification outputs and gating mechanisms that require continuously varying values within a bounded range.

The derivative of the sigmoid function can be expressed directly in terms of its activation output as σ′(z) = σ(z)(1 − σ(z)). If the forward output is stored as A, the backward operation becomes ∂L/∂Z = G ⊙ A ⊙ (1 − A). This formulation avoids recalculating exponential functions during backward execution and demonstrates how forward caches can improve computational efficiency.

A limitation of sigmoid activation is that its derivative becomes very small when the input has a large positive or negative magnitude. Even at its maximum, the derivative equals only 0.25. Repeated multiplication by these small derivatives across multiple hidden layers can substantially reduce gradient magnitudes, contributing to the vanishing gradient problem and limiting effective learning in deep architectures.

The hyperbolic tangent activation function, commonly abbreviated as tanh, maps real-valued inputs into the interval between negative one and positive one. Its derivative can be calculated from the activation output using the expression f′(z) = 1 − tanh²(z). When the forward output is represented by A, the backward gradient is obtained through element-wise multiplication of G and the expression 1 − A².

Compared with sigmoid, tanh produces zero-centered activation values and has a maximum derivative of one. These properties can improve gradient behavior under certain conditions. Nevertheless, tanh also experiences saturation when its input magnitude becomes large, causing its derivative to approach zero. Appropriate initialization and normalization remain important when using this activation in deep or recurrent neural networks.

Modern activation functions such as the Gaussian Error Linear Unit and the Sigmoid Linear Unit introduce smooth nonlinear transformations that preserve useful gradient information across a broader range of input values. Unlike ReLU, these functions do not rely on a hard transition between active and inactive regions. Their backward implementations require differentiating the mathematical expressions used during their forward transformations.

The Sigmoid Linear Unit, also known as SiLU or Swish with a fixed coefficient of one, is defined as f(z) = zσ(z). Applying the product rule produces the derivative f′(z) = σ(z) + zσ(z)(1 − σ(z)). The backward operation multiplies this derivative by the upstream gradient. Caching both the original input and its sigmoid value can reduce redundant computations during gradient evaluation.

The exact Gaussian Error Linear Unit, commonly abbreviated as GELU, is defined as f(z) = zΦ(z), where Φ denotes the cumulative distribution function of the standard normal distribution. Its derivative is f′(z) = Φ(z) + zφ(z), where φ denotes the corresponding probability density function. When an approximate GELU formulation is used, its backward operation must differentiate that same approximation to maintain mathematical consistency.

Softmax differs from element-wise activation functions because each output component depends on every input component within the normalization axis. Consequently, its backward operation cannot be implemented by independently multiplying each upstream gradient by a scalar derivative. Instead, the derivative relationships are represented by a Jacobian matrix that captures interactions between the normalized output probabilities.

For a softmax output vector A, the Jacobian elements are expressed as ∂Aᵢ/∂Zⱼ = Aᵢ(δᵢⱼ − Aⱼ), where δ denotes the Kronecker delta. Rather than explicitly constructing this matrix, the input gradient can be calculated efficiently as A ⊙ (G − sum(G ⊙ A)), with summation performed along the softmax normalization axis and the reduced dimension retained for broadcasting.

When softmax is combined with categorical cross-entropy loss, their derivative expressions can be simplified considerably. For a normalized target distribution Y and predicted probability vector A, the gradient with respect to the original logits becomes A − Y before any batch reduction scaling is applied. Combining these operations into a numerically stable loss module avoids unnecessary intermediate calculations and improves computational reliability.

Numerical stability must be considered when implementing activation functions and their derivatives. Exponential calculations in sigmoid and softmax can overflow when their inputs have extreme magnitudes. Stable implementations use techniques such as sign-dependent sigmoid evaluation and maximum-value subtraction for softmax. Backward computations should reuse stable forward results whenever possible to maintain consistent derivative behavior.

A reusable activation module should maintain a consistent interface with other differentiable layers. Its forward method receives an input tensor and returns the transformed output while preserving the intermediate values required for differentiation. Its backward method receives an upstream gradient and returns the corresponding input gradient, along with any necessary parameter gradient accumulation for learnable activation functions.

The correctness of activation backward operations should be verified through analytical examples and numerical gradient checking. Finite-difference approximations provide a useful reference for evaluating manually implemented derivatives across positive, negative, and near-zero inputs. At nondifferentiable points such as the origin of ReLU, validation should account for the selected derivative convention rather than expecting agreement with a uniquely defined analytical derivative.

Ultimately, backpropagation through activation functions determines how nonlinear transformations influence the transmission of learning signals throughout a neural network. The mathematical properties of each activation directly affect gradient magnitude, numerical stability, and optimization behavior. Understanding and correctly implementing these derivatives establishes the foundation for reliable multilayer architectures, computation graph differentiation, and extensible neural network frameworks from scratch.

활성화 함수를 통한 역전파(Backpropagation through Activation Functions)는 활성화 함수(Activation Function)가 연속적인 계층 사이에서 신호(Signal)와 기울기(Gradient)가 전달되는 방식을 결정하기 때문에 신경망 학습(Neural Network Learning)의 필수적인 구성 요소이다. 선형 계층(Linear Layer)이 입력 특징(Input Feature)에 대한 가중 변환(Weighted Transformation)을 수행하는 반면, 활성화 함수는 비선형 동작(Nonlinear Behavior)을 도입한다. 활성화 함수의 역전파 연산(Backward Operation)은 이러한 비선형 변환(Nonlinear Transformation)을 통해 활성화 이전 값(Pre-activation Value)의 변화가 최종 손실(Final Loss)에 어떠한 영향을 미치는지를 계산한다.

신경망을 처음부터 구현(From Scratch)할 때 각각의 활성화 함수는 순전파 변환(Forward Transformation)과 이에 대응하는 역방향 계산(Backward Computation)을 모두 제공해야 한다. 순전파 연산(Forward Operation)은 활성화 출력(Activation Output)을 결정하며, 역전파 연산은 전달받은 기울기(Incoming Gradient)와 활성화 함수의 국소 도함수(Local Derivative)를 결합한다. 이러한 관계를 통해 비선형 계산 모듈(Nonlinear Computational Module)은 기울기 기반 최적화(Gradient-based Optimization)에 참여할 수 있다.

A = f(Z)로 표현되는 활성화 함수를 고려해 보자. 여기서 Z는 이전 선형 계층(Preceding Linear Layer)에서 생성된 활성화 이전 값을 나타내며, A는 결과로 얻어진 활성화 값(Activation Value)을 나타낸다. 역전파 실행(Backward Execution) 과정에서 활성화 계층(Activation Layer)은 출력에 대한 최종 손실의 민감도(Sensitivity)를 나타내는 상류 기울기(Upstream Gradient) G = ∂L/∂A를 전달받는다. 해당 계층의 역할은 Z에 대한 대응 기울기를 계산하는 것이다.

요소별 활성화 함수(Element-wise Activation Function)의 경우 연쇄 법칙(Chain Rule)은 ∂L/∂Z = G ⊙ f′(Z)라는 표현식을 생성하며, 여기서 기호 ⊙는 요소별 곱셈(Element-wise Multiplication)을 나타낸다. 상류 기울기의 각 요소는 대응하는 활성화 이전 값과 관련된 국소 도함수와 곱해진다. 결과로 얻어진 기울기는 원래 텐서 차원(Tensor Dimension)을 유지하며 이전 계산 계층(Preceding Computational Layer)으로 직접 전달될 수 있다.

선형 계층과 달리 대부분의 일반적인 활성화 함수(Conventional Activation Function)는 학습 가능한 가중치(Trainable Weight)나 편향(Bias)을 포함하지 않는다. 따라서 이러한 함수의 역전파 연산은 매개변수 기울기(Parameter Gradient)보다 입력 기울기(Input Gradient)를 계산하는 데 주로 집중한다. 그러나 학습 가능한 계수(Learnable Coefficient)를 포함하는 활성화 함수는 추가적인 미분 계산(Derivative Calculation)을 필요로 한다. 이러한 차이는 재사용 가능한 신경망 프레임워크(Reusable Neural Network Framework) 내부의 활성화 모듈(Activation Module) 설계에 영향을 미친다.

일반적으로 ReLU라고 불리는 정류 선형 유닛(Rectified Linear Unit)은 신경망에서 가장 널리 사용되는 활성화 함수 중 하나이다. 순전파 변환은 f(z) = max(0, z)로 정의되며, 양의 입력값(Positive Input Value)은 그대로 유지하고 음의 입력값(Negative Input Value)은 0으로 대체한다. 이러한 단순한 변환은 순전파와 역전파 실행 과정 모두에서 계산 효율성(Computational Efficiency)을 유지하면서 비선형성(Nonlinearity)을 도입한다.

ReLU의 도함수(Derivative)는 입력이 양수일 때 1이고, 음수일 때 0이다. 입력이 0인 지점에서는 함수가 미분 가능(Differentiable)하지 않으므로 실제 구현에서는 일반적으로 도함수 값을 0으로 선택한다. 역전파 과정에서 양의 활성화 이전 값은 전달받은 기울기가 변경되지 않고 통과하도록 허용하는 반면, 음의 활성화 이전 값은 대응하는 기울기 기여분(Gradient Contribution)을 차단한다.

NumPy를 사용한 ReLU 역전파 구현(ReLU Backpropagation Implementation)은 \`Z \> 0\`이라는 표현식을 사용하여 원래 입력값으로부터 불리언 마스크(Boolean Mask)를 구성할 수 있다. 상류 기울기에 이러한 마스크를 곱하면 입력 기울기가 생성된다. 도함수는 각각의 활성화 이전 값이 양수인지 여부에만 의존하므로 순전파 실행 과정에서 불리언 마스크를 저장하면 전체 부동소수점 입력 텐서(Floating-point Input Tensor)를 보존하는 방식보다 메모리 요구량(Memory Requirement)을 줄일 수 있다.

ReLU는 활성화된 뉴런(Active Neuron)을 통해 효율적인 기울기 전파(Gradient Propagation)를 제공하지만, 일반적으로 죽은 ReLU 문제(Dying ReLU Problem)라고 알려진 현상을 발생시킬 수 있다. 뉴런이 지속적으로 음의 활성화 이전 값을 전달받으면 국소 도함수는 계속해서 0으로 유지되며, 해당 활성화 함수를 통한 기울기 기반 갱신(Gradient-based Update)이 차단된다. 부적절한 매개변수 초기화(Parameter Initialization) 또는 지나치게 높은 학습률(Learning Rate)은 뉴런이 지속적으로 비활성화(Inactive)될 가능성을 증가시킬 수 있다.

누설 정류 선형 유닛(Leaky Rectified Linear Unit, Leaky ReLU)은 음의 입력값에 대해 0이 아닌 작은 기울기(Slope)를 도입함으로써 이러한 한계를 해결한다. 순전파 변환은 양의 입력값을 그대로 유지하고 음의 입력값에는 일반적으로 작은 양의 상수(Positive Constant)로 선택되는 계수 α를 곱한다. 대응하는 도함수는 양의 입력값에 대해 1이고 음의 입력값에 대해 α가 되므로, 감소되었지만 0이 아닌 기울기가 음의 영역(Negative Region)을 통해 전달될 수 있다.

매개변수형 정류 선형 유닛(Parametric Rectified Linear Unit, PReLU)은 음의 영역 계수(Negative-region Coefficient)를 학습 가능한 매개변수(Trainable Parameter)로 취급함으로써 이러한 개념을 확장한다. 역전파 연산은 입력 기울기뿐만 아니라 학습 가능한 계수와 관련된 기울기도 계산해야 한다. 음의 활성화 이전 값에 대한 계수 기울기(Coefficient Gradient)는 상류 기울기와 원래 입력값을 곱한 후 해당 계수가 공유되는 차원(Dimension)에 걸쳐 합산하여 얻을 수 있다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 실수 입력값(Real-valued Input)을 0과 1 사이의 구간으로 매핑(Mapping)한다. 순전파 변환은 σ(z) = 1/(1 + exp(−z))로 정의된다. 역사적으로 시그모이드 함수는 은닉 계층(Hidden Layer)에서 널리 사용되었으며, 현대 신경망에서는 제한된 범위(Bounded Range) 내에서 연속적으로 변화하는 값이 필요한 이진 분류 출력(Binary Classification Output)과 게이팅 메커니즘(Gating Mechanism)에 자주 사용된다.

시그모이드 함수의 도함수는 활성화 출력에 대한 표현식인 σ′(z) = σ(z)(1 − σ(z))로 직접 나타낼 수 있다. 순전파 출력(Forward Output)이 A로 저장되어 있다면 역전파 연산은 ∂L/∂Z = G ⊙ A ⊙ (1 − A)가 된다. 이러한 표현 방식은 역전파 실행 과정에서 지수 함수(Exponential Function)를 다시 계산할 필요가 없도록 하며, 순전파 캐시(Forward Cache)가 계산 효율성을 어떻게 향상시킬 수 있는지를 보여준다.

시그모이드 활성화 함수의 한계는 입력이 큰 양수 또는 큰 음수일 때 도함수가 매우 작아진다는 것이다. 도함수가 최댓값(Maximum Value)에 도달하더라도 그 값은 0.25에 불과하다. 여러 은닉 계층에 걸쳐 이러한 작은 도함수를 반복적으로 곱하면 기울기 크기(Gradient Magnitude)가 상당히 감소할 수 있으며, 이는 기울기 소실 문제(Vanishing Gradient Problem)의 원인이 되고 심층 아키텍처(Deep Architecture)에서 효과적인 학습을 제한한다.

일반적으로 tanh로 축약되는 쌍곡 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function)는 실수 입력값을 −1과 1 사이의 구간으로 매핑한다. 도함수는 f′(z) = 1 − tanh²(z)라는 표현식을 사용하여 활성화 출력으로부터 계산할 수 있다. 순전파 출력이 A로 표현되는 경우 역전파 기울기(Backward Gradient)는 G와 1 − A²이라는 표현식의 요소별 곱셈을 통해 얻을 수 있다.

시그모이드와 비교할 때 tanh는 0 중심 활성화 값(Zero-centered Activation Value)을 생성하며, 도함수의 최댓값은 1이다. 이러한 특성은 특정 조건에서 기울기 동작(Gradient Behavior)을 개선할 수 있다. 그러나 tanh 역시 입력값의 크기가 커질 때 포화(Saturation) 현상이 발생하며, 이로 인해 도함수가 0에 가까워진다. 따라서 심층 신경망(Deep Neural Network)이나 순환 신경망(Recurrent Neural Network)에서 이러한 활성화 함수를 사용할 때는 적절한 초기화(Initialization)와 정규화(Normalization)가 여전히 중요하다.

가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)과 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)과 같은 현대적인 활성화 함수(Modern Activation Function)는 더욱 넓은 입력값 범위에서 유용한 기울기 정보를 보존하는 부드러운 비선형 변환(Smooth Nonlinear Transformation)을 도입한다. ReLU와 달리 이러한 함수는 활성 영역(Active Region)과 비활성 영역(Inactive Region) 사이의 급격한 전환(Hard Transition)에 의존하지 않는다. 이러한 함수의 역전파 구현(Backward Implementation)은 순전파 변환에 사용된 수학적 표현식(Mathematical Expression)을 미분해야 한다.

계수가 1로 고정된 스위시(Swish)라고도 알려진 시그모이드 선형 유닛(SiLU)은 f(z) = zσ(z)로 정의된다. 곱의 미분 법칙(Product Rule)을 적용하면 도함수 f′(z) = σ(z) + zσ(z)(1 − σ(z))를 얻을 수 있다. 역전파 연산은 이러한 도함수와 상류 기울기를 곱한다. 원래 입력값과 이에 대응하는 시그모이드 값을 모두 캐싱(Caching)하면 기울기 평가(Gradient Evaluation) 과정에서 중복 계산(Redundant Computation)을 줄일 수 있다.

일반적으로 GELU로 축약되는 정확한 가우시안 오차 선형 유닛(Exact Gaussian Error Linear Unit)은 f(z) = zΦ(z)로 정의되며, 여기서 Φ는 표준 정규 분포(Standard Normal Distribution)의 누적 분포 함수(Cumulative Distribution Function, CDF)를 나타낸다. 도함수는 f′(z) = Φ(z) + zφ(z)이며, 여기서 φ는 대응하는 확률 밀도 함수(Probability Density Function, PDF)를 나타낸다. 근사 GELU 표현식(Approximate GELU Formulation)을 사용하는 경우 역전파 연산은 수학적 일관성(Mathematical Consistency)을 유지하기 위해 동일한 근사식을 미분해야 한다.

소프트맥스(Softmax)는 각각의 출력 성분(Output Component)이 정규화 축(Normalization Axis) 내부의 모든 입력 성분(Input Component)에 의존한다는 점에서 요소별 활성화 함수와 다르다. 따라서 소프트맥스의 역전파 연산은 각각의 상류 기울기에 스칼라 도함수(Scalar Derivative)를 독립적으로 곱하는 방식으로 구현할 수 없다. 대신 미분 관계(Derivative Relationship)는 정규화된 출력 확률(Normalized Output Probability) 사이의 상호작용을 반영하는 야코비안 행렬(Jacobian Matrix)로 표현된다.

소프트맥스 출력 벡터(Softmax Output Vector) A에 대한 야코비안 요소(Jacobian Element)는 ∂Aᵢ/∂Zⱼ = Aᵢ(δᵢⱼ − Aⱼ)로 표현되며, 여기서 δ는 크로네커 델타(Kronecker Delta)를 나타낸다. 이러한 행렬을 명시적으로 구성하는 대신 입력 기울기는 A ⊙ (G − sum(G ⊙ A))라는 표현식을 사용하여 효율적으로 계산할 수 있다. 이때 합산 연산(Summation Operation)은 소프트맥스 정규화 축을 따라 수행되며, 브로드캐스팅(Broadcasting)을 위해 축소된 차원(Reduced Dimension)을 유지해야 한다.

소프트맥스가 범주형 교차 엔트로피 손실(Categorical Cross-entropy Loss)과 결합되는 경우 두 연산의 도함수 표현식(Derivative Expression)은 상당히 단순화될 수 있다. 정규화된 목표 분포(Normalized Target Distribution) Y와 예측 확률 벡터(Predicted Probability Vector) A에 대해 원래 로짓(Logit)에 대한 기울기는 배치 축소에 따른 스케일링(Batch Reduction Scaling)이 적용되기 전에 A − Y가 된다. 이러한 연산을 수치적으로 안정적인 손실 모듈(Numerically Stable Loss Module)로 결합하면 불필요한 중간 계산(Intermediate Computation)을 방지하고 계산 신뢰성(Computational Reliability)을 향상시킬 수 있다.

활성화 함수와 그 도함수를 구현할 때는 수치적 안정성(Numerical Stability)을 고려해야 한다. 시그모이드와 소프트맥스의 지수 계산(Exponential Computation)은 입력값이 극단적인 크기를 가질 때 오버플로(Overflow)를 발생시킬 수 있다. 안정적인 구현(Stable Implementation)은 시그모이드에 대한 부호 의존적 평가(Sign-dependent Evaluation)와 소프트맥스에 대한 최댓값 차감(Maximum-value Subtraction)과 같은 기법을 사용한다. 역방향 계산은 일관된 미분 동작(Derivative Behavior)을 유지하기 위해 가능한 경우 안정적인 순전파 결과를 재사용해야 한다.

재사용 가능한 활성화 모듈(Reusable Activation Module)은 다른 미분 가능한 계층(Differentiable Layer)과 일관된 인터페이스(Consistent Interface)를 유지해야 한다. 순전파 메서드(Forward Method)는 입력 텐서(Input Tensor)를 전달받아 미분에 필요한 중간 값(Intermediate Value)을 보존하면서 변환된 출력(Transformed Output)을 반환한다. 역전파 메서드(Backward Method)는 상류 기울기를 전달받아 대응하는 입력 기울기를 반환하며, 학습 가능한 활성화 함수(Learnable Activation Function)의 경우 필요한 매개변수 기울기 누적(Parameter Gradient Accumulation)도 수행한다.

활성화 함수의 역전파 연산에 대한 정확성(Correctness)은 해석적 예제(Analytical Example)와 수치적 기울기 검증(Numerical Gradient Checking)을 통해 확인해야 한다. 유한 차분 근사(Finite-difference Approximation)는 양의 입력값, 음의 입력값, 0에 가까운 입력값(Near-zero Input)에 대해 수동으로 구현된 도함수를 평가하기 위한 유용한 참조 기준(Reference)을 제공한다. ReLU의 원점과 같은 미분 불가능 지점(Nondifferentiable Point)에서는 유일하게 정의된 해석적 도함수(Analytical Derivative)와의 일치를 기대하기보다 선택된 도함수 규약(Derivative Convention)을 고려하여 검증해야 한다.

궁극적으로 활성화 함수를 통한 역전파는 비선형 변환이 신경망 전체에서 학습 신호(Learning Signal)의 전달에 어떠한 영향을 미치는지를 결정한다. 각각의 활성화 함수가 가지는 수학적 특성(Mathematical Property)은 기울기 크기, 수치적 안정성, 최적화 동작(Optimization Behavior)에 직접적인 영향을 미친다. 이러한 도함수를 이해하고 정확하게 구현하는 것은 신뢰할 수 있는 다층 아키텍처(Multilayer Architecture), 계산 그래프 미분(Computation Graph Differentiation), 확장 가능한 신경망 프레임워크(Extensible Neural Network Framework)를 처음부터 구현하기 위한 기반을 확립한다.

## 03.06 Computation Graph Backprop [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Backpropagation through a computation graph provides a general mechanism for calculating derivatives across interconnected mathematical operations. Unlike a strictly sequential neural network, a computation graph can represent branching structures, shared variables, and complex dependencies between intermediate results. This representation establishes the computational foundation for automatic differentiation and enables flexible neural network architectures.

A computation graph represents a mathematical expression as a collection of nodes connected by directed edges. Nodes may represent input variables, trainable parameters, intermediate values, or computational operations, depending on the representation used. Directed edges describe dependencies between these components, indicating how information flows from original inputs toward the final computational result.

When implementing neural networks from scratch, a computation graph provides an abstraction that separates mathematical operations from the overall network architecture. Each operation defines its own forward computation and local backward behavior. The graph records how these operations are connected, allowing a differentiation engine to determine how gradients should propagate without requiring a manually derived expression for the entire network.

During forward execution, computational operations are evaluated according to their dependency relationships. An operation can execute only after the values required by its inputs have become available. Intermediate results are generated and stored as the computation progresses toward the final output. These values subsequently provide the information required to evaluate local derivatives during backward execution.

Consider a simple mathematical expression defined as u = xy, v = u + x, and L = v². The variables x and y represent the original inputs, while u and v represent intermediate computational results. The scalar output L represents the final objective. This expression contains multiplication, addition, and squaring operations, with the variable x participating in more than one computational path.

Suppose the input values are x = 2 and y = 3. During forward execution, the multiplication operation produces u = 6, the addition operation produces v = 8, and the squaring operation produces L = 64. Each intermediate value is associated with the operation that generated it and the input variables on which it depends. These relationships provide the structure required for subsequent gradient propagation.

The backward pass begins by assigning an initial gradient of one to the final scalar objective because the derivative of L with respect to itself equals one. This initial value acts as the starting point for reverse differentiation. Every subsequent backward operation combines its incoming gradient with the local derivatives of its forward transformation, distributing the resulting contributions to its input nodes.

For the squaring operation L = v², the local derivative with respect to v equals 2v. Because the upstream gradient is one and the forward value of v equals eight, the gradient ∂L/∂v becomes sixteen. This gradient is transferred to the node representing v, where it becomes the upstream derivative used by the addition operation that originally generated the intermediate value.

The addition operation v = u + x has a local derivative of one with respect to each input. Consequently, the upstream gradient of sixteen is propagated independently to both u and x. At this stage, the intermediate variable u receives a gradient contribution of sixteen, while x receives a direct gradient contribution of sixteen through its connection to the addition operation.

The multiplication operation u = xy receives an upstream gradient of sixteen. Its local derivative with respect to x equals y, while its local derivative with respect to y equals x. Substituting the original input values produces gradient contributions of sixteen multiplied by three for x and sixteen multiplied by two for y. These calculations yield contributions of forty-eight and thirty-two, respectively.

Because x participates in two distinct computational paths, its total gradient must include both contributions. The direct path through the addition operation contributes sixteen, while the indirect path through multiplication contributes forty-eight. Summing these values produces ∂L/∂x = 64. The variable y participates in only one relevant path, resulting in ∂L/∂y = 32.

This numerical example demonstrates the importance of gradient accumulation in computation graph differentiation. A variable may influence the final objective through multiple downstream operations, and each dependency contributes to its total derivative. Overwriting an existing gradient with a newly calculated contribution would discard information and produce an incorrect representation of the variable\'s influence on the objective.

For ordinary feedforward computations, the graph is generally represented as a directed acyclic graph. Its directed edges establish computational dependencies, while the absence of cycles ensures that operations can be arranged in a valid evaluation order. A topological ordering places every operation after the nodes on which it depends, providing a systematic basis for forward execution and reverse differentiation.

During backward execution, the computation graph is traversed in reverse topological order. This ordering ensures that all relevant gradient contributions from downstream operations have been accumulated before an earlier operation performs its backward calculation. Without this guarantee, a node could propagate an incomplete gradient, causing incorrect derivative values throughout preceding portions of the graph.

A simple automatic differentiation engine can construct a topological ordering through depth-first traversal. Beginning at the final output node, the algorithm recursively visits its predecessor nodes and records each node after visiting its dependencies. A visited-node collection prevents shared nodes from being processed repeatedly. Reversing the resulting sequence provides the execution order required for backward propagation.

Each differentiable value in a minimal computation graph framework can be represented by an object containing numerical data, a gradient buffer, references to predecessor nodes, and a backward function. The numerical data stores the result of forward computation, while the gradient buffer accumulates derivative information. Predecessor references and backward functions collectively describe how gradients should propagate through the graph.

When two differentiable objects are combined through an arithmetic operation, the framework creates a new result object that records the original operands as predecessors. The associated backward function implements the local derivative rules of that operation. For multiplication, the function distributes the incoming gradient to each operand after multiplying it by the forward value of the other operand.

In a Python implementation, operator overloading can make computation graph construction appear similar to ordinary numerical programming. Methods corresponding to addition, multiplication, subtraction, and exponentiation can create graph nodes automatically whenever differentiable objects participate in an expression. This design allows users to construct complex mathematical functions without explicitly declaring every dependency or derivative relationship.

Backward functions may be implemented as closures that retain references to the operands and result of a forward operation. When the backward function is executed, it accesses the accumulated output gradient and calculates the corresponding contributions to its predecessors. These contributions are added to existing gradient buffers, ensuring that shared dependencies are handled correctly without requiring special derivative expressions for every possible graph structure.

Extending computation graph differentiation from scalar values to multidimensional tensors requires additional consideration of tensor shapes, broadcasting, and matrix operations. Element-wise operations generally propagate gradients through element-wise multiplication, while matrix multiplication requires appropriately transposed operands. Broadcasted inputs require gradient reduction across expanded dimensions to restore the original tensor shapes.

Reduction operations such as summation and averaging also require specialized backward behavior. A summation distributes the incoming gradient to every input element that contributed to the reduced result. An averaging operation performs a similar distribution while incorporating the appropriate normalization factor. These local rules allow scalar objectives to propagate derivative information back into multidimensional computational structures.

Computation graph implementations can follow either static or dynamic construction strategies. A static graph defines computational dependencies before execution, allowing graph-level analysis and optimization. A dynamic graph records operations as they execute, making it easier to support conditional logic and variable-length computations. Both approaches rely on the same chain rule and reverse dependency traversal for differentiation.

Memory management becomes increasingly important as computation graphs grow in complexity. Forward values and operation-specific intermediate results must remain available until their corresponding backward operations have completed. Retaining unnecessary graph references can increase memory consumption, while releasing required values prematurely can prevent correct differentiation. Frameworks therefore need explicit policies for graph retention and cache management.

Reliable computation graph backpropagation should be validated using numerical examples, analytical derivatives, and finite-difference gradient checking. Test cases should include sequential operations, branching dependencies, repeated use of the same variable, and tensor broadcasting. These tests help identify incorrect traversal ordering, missing gradient contributions, incompatible tensor dimensions, and unintended reuse of previously accumulated gradients.

Ultimately, computation graph backpropagation generalizes manual layer-level differentiation into a reusable computational mechanism. By recording forward dependencies, evaluating local derivatives, traversing operations in reverse order, and accumulating gradient contributions, a framework can differentiate complex mathematical expressions automatically. Understanding this mechanism establishes the foundation for gradient accumulation, gradient checking, and extensible neural network frameworks developed from scratch.

계산 그래프를 통한 역전파(Backpropagation through a Computation Graph)는 서로 연결된 수학적 연산(Mathematical Operation)에 걸쳐 도함수(Derivative)를 계산하기 위한 일반적인 메커니즘을 제공한다. 엄격한 순차적 신경망(Sequential Neural Network)과 달리 계산 그래프(Computation Graph)는 분기 구조(Branching Structure), 공유 변수(Shared Variable), 중간 결과(Intermediate Result) 사이의 복잡한 의존 관계(Dependency Relationship)를 표현할 수 있다. 이러한 표현 방식은 자동 미분(Automatic Differentiation)의 계산적 기반(Computational Foundation)을 확립하고 유연한 신경망 아키텍처(Neural Network Architecture)를 구현할 수 있도록 한다.

계산 그래프는 수학적 표현식(Mathematical Expression)을 방향성 간선(Directed Edge)으로 연결된 노드(Node)의 집합으로 표현한다. 사용되는 표현 방식(Representation)에 따라 노드는 입력 변수(Input Variable), 학습 가능한 매개변수(Trainable Parameter), 중간 값(Intermediate Value), 계산 연산(Computational Operation)을 나타낼 수 있다. 방향성 간선은 이러한 구성 요소 사이의 의존 관계를 설명하며, 원래 입력값에서 최종 계산 결과(Final Computational Result)까지 정보가 어떻게 전달되는지를 나타낸다.

신경망을 처음부터 구현(From Scratch)할 때 계산 그래프는 수학적 연산을 전체 신경망 아키텍처로부터 분리하는 추상화(Abstraction)를 제공한다. 각각의 연산은 자체 순전파 계산(Forward Computation)과 국소 역전파 동작(Local Backward Behavior)을 정의한다. 계산 그래프는 이러한 연산이 어떻게 연결되어 있는지를 기록하며, 미분 엔진(Differentiation Engine)이 전체 신경망에 대한 미분 표현식을 수동으로 유도하지 않고도 기울기(Gradient)가 어떻게 전달되어야 하는지를 결정할 수 있도록 한다.

순전파 실행(Forward Execution) 과정에서 계산 연산은 각각의 의존 관계에 따라 평가된다. 특정 연산은 입력에 필요한 값이 모두 준비된 이후에만 실행될 수 있다. 계산이 최종 출력(Final Output)을 향해 진행되는 동안 중간 결과가 생성되고 저장된다. 이러한 값은 이후 역전파 실행(Backward Execution) 과정에서 국소 도함수(Local Derivative)를 평가하는 데 필요한 정보를 제공한다.

u = xy, v = u + x, L = v²으로 정의되는 단순한 수학적 표현식을 고려해 보자. 변수 x와 y는 원래 입력값(Original Input)을 나타내며, u와 v는 중간 계산 결과(Intermediate Computational Result)를 나타낸다. 스칼라 출력(Scalar Output) L은 최종 목적 함수(Final Objective)를 나타낸다. 이러한 표현식은 곱셈(Multiplication), 덧셈(Addition), 제곱 연산(Squaring Operation)을 포함하며, 변수 x는 하나 이상의 계산 경로(Computational Path)에 참여한다.

입력값이 x = 2 및 y = 3이라고 가정하자. 순전파 실행 과정에서 곱셈 연산은 u = 6을 생성하고, 덧셈 연산은 v = 8을 생성하며, 제곱 연산은 L = 64를 생성한다. 각각의 중간 값은 해당 값을 생성한 연산 및 해당 값이 의존하는 입력 변수와 연결된다. 이러한 관계는 이후 기울기 전파(Gradient Propagation)에 필요한 구조를 제공한다.

역전파(Backward Pass)는 L 자체에 대한 L의 도함수가 1이기 때문에 최종 스칼라 목적 함수(Final Scalar Objective)에 초기 기울기(Initial Gradient) 1을 할당하는 것으로 시작된다. 이러한 초기 값은 역방향 미분(Reverse Differentiation)의 출발점으로 작용한다. 이후 각각의 역전파 연산(Backward Operation)은 전달받은 기울기(Incoming Gradient)와 자체 순전파 변환(Forward Transformation)의 국소 도함수를 결합하고, 결과로 얻어진 기여분(Contribution)을 입력 노드(Input Node)에 분배한다.

제곱 연산 L = v²에서 v에 대한 국소 도함수는 2v와 같다. 상류 기울기(Upstream Gradient)가 1이고 v의 순전파 값(Forward Value)이 8이므로 기울기 ∂L/∂v는 16이 된다. 이러한 기울기는 v를 나타내는 노드로 전달되며, 해당 노드에서는 원래 중간 값을 생성한 덧셈 연산에서 사용되는 상류 도함수(Upstream Derivative)가 된다.

덧셈 연산 v = u + x는 각각의 입력에 대해 1이라는 국소 도함수를 가진다. 따라서 16이라는 상류 기울기는 u와 x 모두에 독립적으로 전달된다. 이 단계에서 중간 변수(Intermediate Variable) u는 16이라는 기울기 기여분(Gradient Contribution)을 전달받으며, x는 덧셈 연산과의 연결을 통해 16이라는 직접적인 기울기 기여분(Direct Gradient Contribution)을 전달받는다.

곱셈 연산 u = xy는 16이라는 상류 기울기를 전달받는다. x에 대한 국소 도함수는 y와 같으며, y에 대한 국소 도함수는 x와 같다. 원래 입력값을 대입하면 x에 대해서는 16과 3의 곱으로, y에 대해서는 16과 2의 곱으로 기울기 기여분을 계산할 수 있다. 이러한 계산은 각각 48과 32라는 기울기 기여분을 생성한다.

변수 x는 서로 다른 두 개의 계산 경로에 참여하므로 전체 기울기(Total Gradient)는 두 경로의 기여분을 모두 포함해야 한다. 덧셈 연산을 통한 직접 경로(Direct Path)는 16을 기여하며, 곱셈 연산을 통한 간접 경로(Indirect Path)는 48을 기여한다. 이러한 값을 합산하면 ∂L/∂x = 64를 얻을 수 있다. 변수 y는 하나의 관련 경로에만 참여하므로 ∂L/∂y = 32가 된다.

이러한 수치 예제(Numerical Example)는 계산 그래프 미분(Computation Graph Differentiation)에서 기울기 누적(Gradient Accumulation)이 중요한 이유를 보여준다. 하나의 변수는 여러 하류 연산(Downstream Operation)을 통해 최종 목적 함수에 영향을 미칠 수 있으며, 각각의 의존 관계는 전체 도함수(Total Derivative)에 기여한다. 기존 기울기에 새롭게 계산된 기여분을 누적하는 대신 덮어쓰면(Overwriting) 정보가 손실되어 목적 함수에 대한 해당 변수의 영향을 잘못 표현하게 된다.

일반적인 순방향 계산(Feedforward Computation)에서 그래프는 일반적으로 방향성 비순환 그래프(Directed Acyclic Graph, DAG)로 표현된다. 방향성 간선은 계산 의존 관계(Computational Dependency)를 확립하며, 순환(Cycle)이 존재하지 않는다는 특성은 연산을 유효한 평가 순서(Evaluation Order)에 따라 배열할 수 있도록 한다. 위상 정렬(Topological Ordering)은 각각의 연산을 해당 연산이 의존하는 노드 이후에 배치하여 순전파 실행과 역방향 미분을 위한 체계적인 기반을 제공한다.

역전파 실행 과정에서 계산 그래프는 역위상 순서(Reverse Topological Order)에 따라 순회된다. 이러한 순서는 이전 연산이 자체 역방향 계산(Backward Computation)을 수행하기 전에 하류 연산으로부터 발생하는 모든 관련 기울기 기여분이 누적되도록 보장한다. 이러한 보장이 없다면 특정 노드가 불완전한 기울기(Incomplete Gradient)를 전달할 수 있으며, 그 결과 그래프의 이전 영역 전체에서 잘못된 도함수 값(Derivative Value)이 발생할 수 있다.

단순한 자동 미분 엔진(Automatic Differentiation Engine)은 깊이 우선 순회(Depth-first Traversal)를 통해 위상 정렬을 구성할 수 있다. 최종 출력 노드(Final Output Node)에서 시작하여 알고리즘은 이전 노드(Predecessor Node)를 재귀적으로 방문(Recursive Visit)하고, 각 노드의 의존 관계를 방문한 이후 해당 노드를 기록한다. 방문한 노드의 집합(Visited-node Collection)은 공유 노드(Shared Node)가 반복적으로 처리되는 것을 방지한다. 결과로 얻어진 순서를 역순으로 배열하면 역방향 전파(Backward Propagation)에 필요한 실행 순서(Execution Order)를 얻을 수 있다.

최소 구성의 계산 그래프 프레임워크(Minimal Computation Graph Framework)에서 각각의 미분 가능한 값(Differentiable Value)은 수치 데이터(Numerical Data), 기울기 버퍼(Gradient Buffer), 이전 노드에 대한 참조(Reference), 역전파 함수(Backward Function)를 포함하는 객체(Object)로 표현할 수 있다. 수치 데이터는 순전파 계산의 결과를 저장하며, 기울기 버퍼는 미분 정보(Derivative Information)를 누적한다. 이전 노드 참조(Predecessor Reference)와 역전파 함수는 기울기가 그래프를 통해 어떻게 전달되어야 하는지를 종합적으로 설명한다.

두 개의 미분 가능한 객체(Differentiable Object)가 산술 연산(Arithmetic Operation)을 통해 결합되면 프레임워크는 원래 피연산자(Original Operand)를 이전 노드로 기록하는 새로운 결과 객체(Result Object)를 생성한다. 관련 역전파 함수는 해당 연산의 국소 미분 규칙(Local Derivative Rule)을 구현한다. 곱셈의 경우 해당 함수는 전달받은 기울기에 다른 피연산자의 순전파 값을 곱한 후 각각의 피연산자에 분배한다.

Python 구현(Python Implementation)에서 연산자 오버로딩(Operator Overloading)은 계산 그래프 구성(Computation Graph Construction)이 일반적인 수치 프로그래밍(Numerical Programming)과 유사하게 보이도록 할 수 있다. 덧셈, 곱셈, 뺄셈(Subtraction), 거듭제곱(Exponentiation)에 대응하는 메서드(Method)는 미분 가능한 객체가 표현식에 참여할 때마다 그래프 노드(Graph Node)를 자동으로 생성할 수 있다. 이러한 설계는 사용자가 모든 의존 관계나 미분 관계를 명시적으로 선언하지 않고도 복잡한 수학적 함수(Mathematical Function)를 구성할 수 있도록 한다.

역전파 함수는 순전파 연산의 피연산자와 결과에 대한 참조를 유지하는 클로저(Closure)로 구현할 수 있다. 역전파 함수가 실행되면 누적된 출력 기울기(Accumulated Output Gradient)에 접근하고 이전 노드에 대한 대응 기여분을 계산한다. 이러한 기여분은 기존 기울기 버퍼에 더해지며, 가능한 모든 그래프 구조(Graph Structure)에 대해 별도의 미분 표현식(Derivative Expression)을 정의하지 않고도 공유 의존 관계(Shared Dependency)가 정확하게 처리되도록 보장한다.

계산 그래프 미분을 스칼라 값(Scalar Value)에서 다차원 텐서(Multidimensional Tensor)로 확장하려면 텐서 형상(Tensor Shape), 브로드캐스팅(Broadcasting), 행렬 연산(Matrix Operation)을 추가적으로 고려해야 한다. 요소별 연산(Element-wise Operation)은 일반적으로 요소별 곱셈(Element-wise Multiplication)을 통해 기울기를 전달하는 반면, 행렬 곱셈(Matrix Multiplication)은 적절하게 전치된 피연산자(Transposed Operand)를 필요로 한다. 브로드캐스팅된 입력(Broadcasted Input)은 원래 텐서 형상을 복원하기 위해 확장된 차원(Expanded Dimension)에 걸친 기울기 축소 연산(Gradient Reduction)을 필요로 한다.

합산(Summation)과 평균(Averaging)과 같은 축소 연산(Reduction Operation) 역시 특수한 역전파 동작(Specialized Backward Behavior)을 필요로 한다. 합산 연산은 축소된 결과(Reduced Result)에 기여한 모든 입력 요소(Input Element)에 전달받은 기울기를 분배한다. 평균 연산은 적절한 정규화 계수(Normalization Factor)를 반영하면서 유사한 분배를 수행한다. 이러한 국소 규칙(Local Rule)을 통해 스칼라 목적 함수는 다차원 계산 구조(Multidimensional Computational Structure)로 미분 정보를 역방향으로 전달할 수 있다.

계산 그래프 구현(Computation Graph Implementation)은 정적 구성 전략(Static Construction Strategy) 또는 동적 구성 전략(Dynamic Construction Strategy)을 따를 수 있다. 정적 그래프(Static Graph)는 실행 이전에 계산 의존 관계를 정의하여 그래프 수준 분석(Graph-level Analysis)과 최적화(Optimization)를 가능하게 한다. 동적 그래프(Dynamic Graph)는 연산이 실행되는 과정에서 이를 기록하므로 조건부 논리(Conditional Logic)와 가변 길이 계산(Variable-length Computation)을 더욱 쉽게 지원할 수 있다. 두 접근 방식 모두 미분을 위해 동일한 연쇄 법칙(Chain Rule)과 역방향 의존 관계 순회(Reverse Dependency Traversal)에 의존한다.

계산 그래프의 복잡성(Complexity)이 증가함에 따라 메모리 관리(Memory Management)는 더욱 중요해진다. 순전파 값과 연산별 중간 결과(Operation-specific Intermediate Result)는 대응하는 역전파 연산이 완료될 때까지 사용 가능한 상태로 유지되어야 한다. 불필요한 그래프 참조(Graph Reference)를 유지하면 메모리 소비량(Memory Consumption)이 증가할 수 있으며, 필요한 값을 너무 일찍 해제하면 정확한 미분을 수행할 수 없게 된다. 따라서 프레임워크는 그래프 유지(Graph Retention)와 캐시 관리(Cache Management)를 위한 명시적인 정책(Explicit Policy)을 필요로 한다.

신뢰할 수 있는 계산 그래프 역전파(Computation Graph Backpropagation)는 수치 예제, 해석적 도함수(Analytical Derivative), 유한 차분 기울기 검증(Finite-difference Gradient Checking)을 사용하여 검증해야 한다. 테스트 사례(Test Case)는 순차 연산(Sequential Operation), 분기 의존 관계(Branching Dependency), 동일한 변수의 반복적인 사용, 텐서 브로드캐스팅(Tensor Broadcasting)을 포함해야 한다. 이러한 테스트는 잘못된 순회 순서(Traversal Order), 누락된 기울기 기여분(Missing Gradient Contribution), 호환되지 않는 텐서 차원(Incompatible Tensor Dimension), 이전에 누적된 기울기의 의도하지 않은 재사용을 식별하는 데 도움이 된다.

궁극적으로 계산 그래프 역전파는 수동 계층 수준 미분(Manual Layer-level Differentiation)을 재사용 가능한 계산 메커니즘(Reusable Computational Mechanism)으로 일반화한다. 순전파 의존 관계(Forward Dependency)를 기록하고, 국소 도함수를 평가하며, 연산을 역순으로 순회하고, 기울기 기여분을 누적함으로써 프레임워크는 복잡한 수학적 표현식을 자동으로 미분할 수 있다. 이러한 메커니즘을 이해하는 것은 기울기 누적(Gradient Accumulation), 기울기 검증(Gradient Checking), 처음부터 개발하는 확장 가능한 신경망 프레임워크(Extensible Neural Network Framework)를 위한 기반을 확립한다.

## 03.07 Gradient Accumulation [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Gradient accumulation is a fundamental mechanism in neural network training that combines multiple derivative contributions into a single gradient associated with a variable or trainable parameter. Whenever a variable participates in multiple computational paths, its total derivative must reflect the contributions from every relevant path. This principle is essential for implementing mathematically correct backpropagation.

Within a neural network framework developed from scratch, gradient accumulation connects the mathematical principles of differentiation with the practical management of gradient buffers. Each differentiable variable maintains a storage location for its gradient, allowing successive backward operations to contribute derivative information. These contributions collectively represent the sensitivity of the final objective to that variable.

The mathematical foundation of gradient accumulation originates from the multivariable chain rule. When a variable influences the final loss through several intermediate operations, its total derivative equals the sum of the derivative contributions associated with those operations. Each computational path contributes a product of local derivatives, while the complete gradient combines these products through addition.

Consider a mathematical expression defined as u = xy, v = u + x, and L = v². The variable x participates in both multiplication and addition, creating two computational paths toward the final objective. During backward execution, the addition operation contributes directly to the gradient of x, while the multiplication operation generates an additional contribution through the intermediate variable u.

When x = 2 and y = 3, the forward computation produces u = 6, v = 8, and L = 64. Backpropagation through the addition operation contributes sixteen to the gradient of x, while differentiation through the multiplication operation contributes forty-eight. Accumulating these values produces a total gradient of sixty-four, demonstrating why individual derivative contributions must not overwrite one another.

In a minimal automatic differentiation engine, every backward function should add its calculated contribution to the gradient buffer of the corresponding input node. An operation such as \`node.grad += contribution\` expresses this accumulation behavior directly. In contrast, assigning a contribution through \`node.grad = contribution\` can discard derivatives generated by other computational paths and produce incorrect results.

Gradient accumulation is closely associated with reverse topological traversal of computation graphs. Before an intermediate node executes its backward function, all gradient contributions from its downstream dependencies must be collected. Once the complete upstream gradient becomes available, the node applies its local derivative rules and distributes the resulting contributions to its predecessors.

Shared parameters provide another important example of gradient accumulation. A single weight matrix may be reused across multiple computational operations, as occurs in recurrent neural networks and architectures employing weight sharing. Although each operation produces an independent derivative contribution, these contributions must be accumulated within the gradient buffer associated with the original shared parameter.

Gradient accumulation also occurs naturally when a linear layer processes a batch of training samples. For the transformation Z = XW + b, the weight gradient is calculated as XᵀG, where G represents the upstream gradient. This matrix multiplication implicitly sums the derivative contributions from individual samples, while the bias gradient explicitly sums the upstream gradient across the batch dimension.

Beyond accumulation within a single computation graph, gradient accumulation can be intentionally performed across multiple training batches. Instead of updating model parameters immediately after every backward pass, the framework preserves the calculated gradients and adds contributions from subsequent batches. The optimizer performs a parameter update only after a predefined accumulation interval has been completed.

This approach is particularly useful when hardware memory limitations prevent a neural network from processing a sufficiently large batch simultaneously. A large batch can be divided into smaller computational units commonly referred to as micro-batches. Each micro-batch undergoes independent forward and backward execution, while its parameter gradients contribute to a shared accumulation buffer.

The effective batch size represents the total number of training samples contributing to a single optimizer update. For example, when a framework processes micro-batches containing sixteen samples and accumulates gradients across eight consecutive micro-batches, the effective batch size becomes 128. This strategy reduces peak activation memory requirements without requiring all 128 samples to be processed simultaneously.

Correct gradient normalization is essential when implementing accumulation across micro-batches. If each micro-batch contains the same number of samples and its loss is calculated as a mean, the resulting gradient must be divided by the number of accumulation steps before the optimizer update. Without this normalization, the accumulated gradient represents a sum of micro-batch means rather than the intended overall batch mean.

For example, suppose four equally sized micro-batches produce gradients of 0.2, 0.4, −0.1, and 0.3 for a particular parameter. Their accumulated gradient equals 0.8, while the normalized gradient equals 0.2. Applying stochastic gradient descent with a learning rate of 0.01 decreases the parameter by 0.002, corresponding to the average derivative contribution across the four micro-batches.

When micro-batches contain different numbers of samples, dividing the accumulated gradients by the number of accumulation steps may produce incorrect weighting. Each micro-batch mean gradient should instead be multiplied by its sample count, and the accumulated result should be divided by the total number of samples. This ensures that every training sample contributes equally to the effective batch gradient.

A reusable parameter container should maintain both numerical parameter values and corresponding gradient buffers. In a NumPy-based framework, these buffers can be initialized using \`np.zeros_like(parameter.data)\`, ensuring compatibility with the parameter dimensions and data type. Backward operations subsequently add their calculated derivatives to these buffers without directly modifying the parameter values.

Gradient resetting establishes the boundary between independent optimization cycles. A method commonly named \`zero_grad()\` clears accumulated gradients before a new accumulation cycle begins. If this operation is omitted, derivative contributions from previous optimization cycles may remain in memory and become incorrectly combined with gradients calculated using updated parameter values.

The lifecycle of intermediate gradients must be distinguished from that of trainable parameter gradients. Intermediate node gradients generally belong to a particular backward traversal and should be initialized appropriately for each independent differentiation operation. Parameter gradients, however, may intentionally persist across several backward passes until the corresponding optimizer update has been completed.

During an accumulation cycle, all micro-batches should generally be evaluated using the same trainable parameter values. Updating parameters between micro-batches changes the mathematical point at which subsequent gradients are evaluated. Consequently, the accumulated result would no longer represent the gradient of a single effective batch evaluated under a consistent parameter configuration.

The optimizer must remain independent of individual backward operations. After the required gradients have been accumulated and normalized, the optimizer applies its parameter update according to the selected optimization algorithm. For momentum-based or adaptive optimizers, internal state variables and optimization step counters should also advance once per completed accumulation cycle rather than once per micro-batch.

Special attention is required when the final accumulation cycle contains fewer micro-batches than originally configured. This situation frequently occurs when the dataset size is not divisible by the effective batch size. The remaining gradients should be normalized according to the actual number of contributing samples and processed through a final optimizer update, unless the training configuration intentionally discards incomplete batches.

Although gradient accumulation can approximate large-batch training, mathematical equivalence is not guaranteed for every neural network architecture. Batch normalization calculates statistics using the samples available within each forward pass, meaning that separate micro-batches can produce different activation values from a single large batch. Stochastic operations such as dropout can also introduce differences between execution strategies.

Numerical precision represents another important consideration. Repeated addition of gradient contributions can introduce floating-point rounding errors, particularly when low-precision data types are used. Mixed-precision training systems commonly maintain accumulation buffers in higher precision, such as FP32, to reduce numerical error and preserve small derivative contributions that might otherwise be lost.

Gradient clipping should generally be performed after the complete effective batch gradient has been accumulated and normalized. Clipping individual micro-batch gradients before accumulation changes their relative contributions and may produce a different optimization direction. Applying clipping to the final accumulated gradient preserves the intended behavior of the selected gradient clipping strategy.

Reliable gradient accumulation should be verified through controlled numerical experiments. A framework can compare the gradients produced by a single large batch against those obtained by accumulating several smaller micro-batches under identical parameter values and compatible model behavior. Agreement within an appropriate numerical tolerance provides evidence that accumulation, normalization, and gradient resetting have been implemented correctly.

Ultimately, gradient accumulation serves two complementary purposes within neural network frameworks. It ensures mathematical correctness when multiple computational paths contribute to the same variable, while also enabling memory-efficient training through micro-batch processing. Understanding these mechanisms establishes the foundation for reliable gradient checking, optimizer integration, training loop design, and scalable neural network implementations from scratch.

기울기 누적(Gradient Accumulation)은 여러 미분 기여분(Derivative Contribution)을 변수(Variable) 또는 학습 가능한 매개변수(Trainable Parameter)와 관련된 하나의 기울기(Gradient)로 결합하는 신경망 학습(Neural Network Training)의 기본적인 메커니즘이다. 특정 변수가 여러 계산 경로(Computational Path)에 참여할 때마다 해당 변수의 전체 도함수(Total Derivative)는 모든 관련 경로에서 발생하는 기여분을 반영해야 한다. 이러한 원리는 수학적으로 정확한 역전파(Backpropagation)를 구현하는 데 필수적이다.

처음부터 개발하는 신경망 프레임워크(Neural Network Framework)에서 기울기 누적은 미분(Differentiation)의 수학적 원리와 기울기 버퍼(Gradient Buffer)의 실질적인 관리를 연결한다. 각각의 미분 가능한 변수(Differentiable Variable)는 자체 기울기를 위한 저장 공간(Storage Location)을 유지하여 연속적인 역전파 연산(Backward Operation)이 미분 정보(Derivative Information)를 기여할 수 있도록 한다. 이러한 기여분은 해당 변수에 대한 최종 목적 함수(Final Objective)의 민감도(Sensitivity)를 종합적으로 나타낸다.

기울기 누적의 수학적 기반(Mathematical Foundation)은 다변수 연쇄 법칙(Multivariable Chain Rule)에서 비롯된다. 특정 변수가 여러 중간 연산(Intermediate Operation)을 통해 최종 손실(Final Loss)에 영향을 미치는 경우 해당 변수의 전체 도함수는 이러한 연산과 관련된 미분 기여분의 합과 같다. 각각의 계산 경로는 국소 도함수(Local Derivative)의 곱을 기여하며, 전체 기울기(Complete Gradient)는 이러한 곱을 덧셈(Addition)을 통해 결합한다.

u = xy, v = u + x, L = v²으로 정의되는 수학적 표현식(Mathematical Expression)을 고려해 보자. 변수 x는 곱셈(Multiplication)과 덧셈에 모두 참여하여 최종 목적 함수로 향하는 두 개의 계산 경로를 생성한다. 역전파 실행(Backward Execution) 과정에서 덧셈 연산(Addition Operation)은 x의 기울기에 직접적으로 기여하는 반면, 곱셈 연산(Multiplication Operation)은 중간 변수(Intermediate Variable) u를 통해 추가적인 기여분을 생성한다.

x = 2 및 y = 3인 경우 순전파 계산(Forward Computation)은 u = 6, v = 8, L = 64를 생성한다. 덧셈 연산을 통한 역전파는 x의 기울기에 16을 기여하며, 곱셈 연산을 통한 미분은 48을 기여한다. 이러한 값을 누적하면 64라는 전체 기울기를 얻을 수 있으며, 이는 개별 미분 기여분(Individual Derivative Contribution)이 서로를 덮어써서는 안 되는 이유를 보여준다.

최소 구성의 자동 미분 엔진(Minimal Automatic Differentiation Engine)에서 모든 역전파 함수(Backward Function)는 계산된 기여분을 대응하는 입력 노드(Input Node)의 기울기 버퍼에 더해야 한다. \`node.grad += contribution\`과 같은 연산은 이러한 누적 동작(Accumulation Behavior)을 직접적으로 표현한다. 반면 \`node.grad = contribution\`을 통해 기여분을 할당(Assignment)하면 다른 계산 경로에서 생성된 도함수가 손실되어 잘못된 결과를 생성할 수 있다.

기울기 누적은 계산 그래프(Computation Graph)의 역위상 순회(Reverse Topological Traversal)와 밀접하게 관련되어 있다. 중간 노드(Intermediate Node)가 자체 역전파 함수를 실행하기 전에 하류 의존 관계(Downstream Dependency)에서 발생하는 모든 기울기 기여분(Gradient Contribution)이 수집되어야 한다. 완전한 상류 기울기(Upstream Gradient)가 준비되면 해당 노드는 자체 국소 미분 규칙(Local Derivative Rule)을 적용하고 결과로 얻어진 기여분을 이전 노드(Predecessor Node)에 분배한다.

공유 매개변수(Shared Parameter)는 기울기 누적의 또 다른 중요한 사례를 제공한다. 순환 신경망(Recurrent Neural Network)과 가중치 공유(Weight Sharing)를 사용하는 아키텍처에서 나타나는 것처럼 하나의 가중치 행렬(Weight Matrix)이 여러 계산 연산에 걸쳐 재사용될 수 있다. 각각의 연산은 독립적인 미분 기여분(Independent Derivative Contribution)을 생성하지만, 이러한 기여분은 원래 공유 매개변수와 관련된 기울기 버퍼 내부에 누적되어야 한다.

선형 계층(Linear Layer)이 학습 샘플(Training Sample)의 배치를 처리할 때도 기울기 누적은 자연스럽게 발생한다. 변환 Z = XW + b에서 가중치 기울기(Weight Gradient)는 XᵀG로 계산되며, 여기서 G는 상류 기울기를 나타낸다. 이러한 행렬 곱셈(Matrix Multiplication)은 개별 샘플에서 발생하는 미분 기여분을 암묵적으로 합산하는 반면, 편향 기울기(Bias Gradient)는 배치 차원(Batch Dimension)에 걸쳐 상류 기울기를 명시적으로 합산한다.

단일 계산 그래프 내부에서의 누적을 넘어 여러 학습 배치(Training Batch)에 걸쳐 의도적으로 기울기 누적을 수행할 수도 있다. 각각의 역전파(Backward Pass) 직후 모델 매개변수(Model Parameter)를 즉시 갱신하는 대신, 프레임워크는 계산된 기울기를 보존하고 이후 배치에서 발생하는 기여분을 더한다. 최적화기(Optimizer)는 사전에 정의된 누적 구간(Accumulation Interval)이 완료된 이후에만 매개변수 갱신(Parameter Update)을 수행한다.

이러한 접근 방식은 하드웨어 메모리 제약(Hardware Memory Limitation)으로 인해 신경망이 충분히 큰 배치를 동시에 처리할 수 없는 경우 특히 유용하다. 대규모 배치(Large Batch)는 일반적으로 마이크로 배치(Micro-batch)라고 불리는 더 작은 계산 단위(Computational Unit)로 분할할 수 있다. 각각의 마이크로 배치는 독립적인 순전파 및 역전파 실행을 수행하며, 해당 매개변수 기울기(Parameter Gradient)는 공유 누적 버퍼(Shared Accumulation Buffer)에 기여한다.

유효 배치 크기(Effective Batch Size)는 단일 최적화기 갱신(Optimizer Update)에 기여하는 전체 학습 샘플의 수를 나타낸다. 예를 들어 프레임워크가 16개의 샘플을 포함하는 마이크로 배치를 처리하고 연속적인 8개의 마이크로 배치에 걸쳐 기울기를 누적하면 유효 배치 크기는 128이 된다. 이러한 전략은 128개의 샘플을 모두 동시에 처리하지 않고도 최대 활성화 메모리 요구량(Peak Activation Memory Requirement)을 줄일 수 있다.

마이크로 배치에 걸친 누적을 구현할 때는 정확한 기울기 정규화(Gradient Normalization)가 필수적이다. 각각의 마이크로 배치가 동일한 수의 샘플을 포함하고 손실이 평균(Mean)으로 계산되는 경우 결과로 얻어진 기울기는 최적화기 갱신 이전에 누적 단계 수(Number of Accumulation Steps)로 나누어야 한다. 이러한 정규화가 없다면 누적 기울기(Accumulated Gradient)는 의도한 전체 배치 평균(Overall Batch Mean)이 아니라 마이크로 배치 평균의 합(Sum of Micro-batch Means)을 나타내게 된다.

예를 들어 동일한 크기의 네 개 마이크로 배치가 특정 매개변수에 대해 각각 0.2, 0.4, −0.1, 0.3이라는 기울기를 생성한다고 가정하자. 이러한 값의 누적 기울기는 0.8이며, 정규화된 기울기(Normalized Gradient)는 0.2이다. 학습률(Learning Rate) 0.01을 사용하는 확률적 경사 하강법(Stochastic Gradient Descent, SGD)을 적용하면 매개변수 값은 0.002만큼 감소하며, 이는 네 개 마이크로 배치에 걸친 평균 미분 기여분(Average Derivative Contribution)에 해당한다.

마이크로 배치가 서로 다른 수의 샘플을 포함하는 경우 누적된 기울기를 누적 단계 수로 나누면 잘못된 가중치 부여(Incorrect Weighting)가 발생할 수 있다. 대신 각각의 마이크로 배치 평균 기울기(Micro-batch Mean Gradient)에 해당 샘플 수(Sample Count)를 곱하고, 누적된 결과를 전체 샘플 수(Total Number of Samples)로 나누어야 한다. 이를 통해 모든 학습 샘플이 유효 배치 기울기(Effective Batch Gradient)에 동일하게 기여하도록 보장할 수 있다.

재사용 가능한 매개변수 컨테이너(Reusable Parameter Container)는 수치적 매개변수 값(Numerical Parameter Value)과 이에 대응하는 기울기 버퍼를 모두 유지해야 한다. NumPy 기반 프레임워크(NumPy-based Framework)에서 이러한 버퍼는 \`np.zeros_like(parameter.data)\`를 사용하여 초기화할 수 있으며, 이를 통해 매개변수 차원(Parameter Dimension) 및 데이터 유형(Data Type)과의 호환성(Compatibility)을 보장할 수 있다. 이후 역전파 연산은 매개변수 값을 직접 변경하지 않고 계산된 도함수를 이러한 버퍼에 더한다.

기울기 초기화(Gradient Resetting)는 독립적인 최적화 주기(Independent Optimization Cycle) 사이의 경계를 설정한다. 일반적으로 \`zero_grad()\`라고 명명되는 메서드(Method)는 새로운 누적 주기(Accumulation Cycle)가 시작되기 전에 누적된 기울기를 초기화한다. 이러한 연산이 누락되면 이전 최적화 주기에서 발생한 미분 기여분이 메모리에 남아 갱신된 매개변수 값(Updated Parameter Value)을 사용하여 계산된 기울기와 잘못 결합될 수 있다.

중간 기울기(Intermediate Gradient)의 생명주기(Lifecycle)는 학습 가능한 매개변수 기울기의 생명주기와 구분되어야 한다. 중간 노드 기울기(Intermediate Node Gradient)는 일반적으로 특정 역전파 순회(Backward Traversal)에 속하며, 각각의 독립적인 미분 연산(Differentiation Operation)에 대해 적절하게 초기화되어야 한다. 그러나 매개변수 기울기는 대응하는 최적화기 갱신이 완료될 때까지 여러 역전파 과정에 걸쳐 의도적으로 유지될 수 있다.

누적 주기 동안 모든 마이크로 배치는 일반적으로 동일한 학습 가능한 매개변수 값을 사용하여 평가되어야 한다. 마이크로 배치 사이에서 매개변수를 갱신하면 이후 기울기가 평가되는 수학적 지점(Mathematical Point)이 변경된다. 결과적으로 누적된 결과는 더 이상 일관된 매개변수 구성(Consistent Parameter Configuration)에서 평가된 단일 유효 배치(Single Effective Batch)의 기울기를 나타내지 않게 된다.

최적화기는 개별 역전파 연산으로부터 독립적으로 유지되어야 한다. 필요한 기울기가 누적되고 정규화된 이후 최적화기는 선택된 최적화 알고리즘(Optimization Algorithm)에 따라 매개변수 갱신을 적용한다. 모멘텀 기반 최적화기(Momentum-based Optimizer) 또는 적응형 최적화기(Adaptive Optimizer)의 경우 내부 상태 변수(Internal State Variable)와 최적화 단계 카운터(Optimization Step Counter) 역시 마이크로 배치마다 갱신되는 것이 아니라 완료된 누적 주기마다 한 번씩 갱신되어야 한다.

최종 누적 주기(Final Accumulation Cycle)가 원래 설정된 수보다 적은 마이크로 배치를 포함하는 경우에는 특별한 주의가 필요하다. 이러한 상황은 데이터셋 크기(Dataset Size)가 유효 배치 크기로 나누어떨어지지 않을 때 자주 발생한다. 학습 구성(Training Configuration)이 불완전한 배치(Incomplete Batch)를 의도적으로 제외하도록 설정되지 않았다면, 남은 기울기는 실제로 기여한 샘플 수에 따라 정규화되고 최종 최적화기 갱신(Final Optimizer Update)을 통해 처리되어야 한다.

기울기 누적은 대규모 배치 학습(Large-batch Training)을 근사할 수 있지만, 모든 신경망 아키텍처에서 수학적 동등성(Mathematical Equivalence)이 보장되는 것은 아니다. 배치 정규화(Batch Normalization)는 각각의 순전파 과정에서 사용 가능한 샘플을 기반으로 통계량(Statistics)을 계산하므로, 분리된 마이크로 배치는 단일 대규모 배치와 서로 다른 활성화 값(Activation Value)을 생성할 수 있다. 드롭아웃(Dropout)과 같은 확률적 연산(Stochastic Operation) 역시 실행 전략(Execution Strategy) 사이에 차이를 발생시킬 수 있다.

수치적 정밀도(Numerical Precision)는 또 다른 중요한 고려 사항이다. 기울기 기여분의 반복적인 덧셈은 특히 저정밀도 데이터 유형(Low-precision Data Type)을 사용할 때 부동소수점 반올림 오차(Floating-point Rounding Error)를 발생시킬 수 있다. 혼합 정밀도 학습 시스템(Mixed-precision Training System)은 일반적으로 수치 오차(Numerical Error)를 줄이고 손실될 수 있는 작은 미분 기여분을 보존하기 위해 FP32와 같은 고정밀도(Higher Precision) 형식으로 누적 버퍼를 유지한다.

기울기 클리핑(Gradient Clipping)은 일반적으로 전체 유효 배치 기울기가 누적되고 정규화된 이후에 수행해야 한다. 누적 이전에 개별 마이크로 배치 기울기에 클리핑을 적용하면 상대적인 기여도(Relative Contribution)가 변경되어 서로 다른 최적화 방향(Optimization Direction)이 생성될 수 있다. 최종 누적 기울기(Final Accumulated Gradient)에 클리핑을 적용하면 선택된 기울기 클리핑 전략(Gradient Clipping Strategy)의 의도된 동작을 유지할 수 있다.

신뢰할 수 있는 기울기 누적(Reliable Gradient Accumulation)은 통제된 수치 실험(Controlled Numerical Experiment)을 통해 검증해야 한다. 프레임워크는 동일한 매개변수 값과 호환되는 모델 동작(Model Behavior) 조건에서 단일 대규모 배치로 생성된 기울기와 여러 개의 작은 마이크로 배치를 누적하여 얻은 기울기를 비교할 수 있다. 적절한 수치적 허용 오차(Numerical Tolerance) 범위 내에서 두 결과가 일치한다면 누적, 정규화, 기울기 초기화가 정확하게 구현되었다는 근거를 제공한다.

궁극적으로 기울기 누적은 신경망 프레임워크 내부에서 상호 보완적인 두 가지 목적(Complementary Purpose)을 수행한다. 여러 계산 경로가 동일한 변수에 기여할 때 수학적 정확성(Mathematical Correctness)을 보장하는 동시에 마이크로 배치 처리(Micro-batch Processing)를 통해 메모리 효율적인 학습(Memory-efficient Training)을 가능하게 한다. 이러한 메커니즘을 이해하는 것은 신뢰할 수 있는 기울기 검증(Gradient Checking), 최적화기 통합(Optimizer Integration), 학습 루프 설계(Training Loop Design), 확장 가능한 신경망 구현(Scalable Neural Network Implementation)을 처음부터 개발하기 위한 기반을 확립한다.

## 03.08 Gradient Checking [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

Gradient checking is a systematic verification technique used to determine whether the derivatives calculated through backpropagation are mathematically correct. When developing neural networks from scratch, even minor errors in derivative expressions, tensor operations, or gradient accumulation can prevent successful learning. Gradient checking provides an independent numerical reference against which manually implemented backward operations can be evaluated.

The fundamental principle of gradient checking involves comparing analytical gradients with numerical gradients. Analytical gradients are obtained by applying differentiation rules and propagating derivative information through the computation graph. Numerical gradients are estimated by observing how small changes in individual input variables or trainable parameters affect the value of the final scalar objective.

Consider a scalar loss function L(θ), where θ represents a trainable parameter. The analytical gradient is expressed as ∂L/∂θ and describes the instantaneous rate of change of the loss with respect to that parameter. A numerical approximation estimates this derivative by evaluating the loss at parameter values located slightly above and below the original value of θ.

One of the simplest numerical differentiation techniques is the forward difference method. Given a small positive perturbation ε, the derivative can be approximated as [L(θ + ε) − L(θ)]/ε. Although this expression is straightforward to implement, its approximation error is generally proportional to ε for sufficiently smooth functions, making it less accurate than alternative methods.

The central difference method provides a more accurate numerical approximation by evaluating the objective on both sides of the original parameter value. Its expression is [L(θ + ε) − L(θ − ε)]/(2ε). For sufficiently smooth functions, the leading truncation error is proportional to ε², making central differences particularly suitable for verifying manually implemented neural network gradients.

Consider a simple scalar function defined as L(θ) = θ². Its analytical derivative is ∂L/∂θ = 2θ. When θ = 3, the analytical gradient equals six. Using a perturbation of ε = 0.0001, the numerical gradient can be estimated by subtracting the squared value of 2.9999 from the squared value of 3.0001 and dividing the result by 0.0002, producing approximately six.

Although this example involves a single scalar variable, the same principle applies to neural networks containing multidimensional parameter tensors. Each parameter element can be perturbed independently while all other elements remain unchanged. The resulting variation in the scalar loss provides a numerical estimate of the partial derivative associated with that particular parameter element.

For a weight matrix W, gradient checking evaluates individual elements Wᵢⱼ by temporarily increasing and decreasing their values by ε. The corresponding loss values are used to calculate numerical derivatives, which are stored in a matrix with the same dimensions as W. This matrix can then be compared directly with the analytical weight gradient generated by the backward operation.

A complete gradient checking procedure begins by establishing a fixed set of input samples, target values, and model parameters. The framework performs a normal forward pass, calculates the scalar loss, and executes backpropagation to obtain analytical gradients. These gradients must be preserved before numerical perturbations are introduced into the parameter tensors.

During numerical gradient calculation, each selected parameter element is temporarily modified twice. The first modification increases the original value by ε, while the second decreases it by the same amount. A new forward pass and loss evaluation are performed after each modification. Once the numerical derivative has been calculated, the original parameter value must be restored.

The perturbation process must not trigger optimizer updates or unintentionally modify other trainable parameters. Numerical differentiation assumes that the objective is evaluated at neighboring points within an otherwise unchanged parameter configuration. Any additional parameter modification would introduce unrelated variations into the loss and invalidate the resulting gradient approximation.

The selection of the perturbation magnitude ε requires careful consideration. If ε is excessively large, the numerical approximation may fail to represent the local derivative accurately because the function changes significantly across the evaluation interval. If ε is excessively small, floating-point rounding and cancellation errors may dominate the difference between the two calculated loss values.

For gradient checking performed with double-precision floating-point values, a perturbation near 0.00001 often provides a useful starting point. However, no single perturbation magnitude is optimal for every mathematical function or parameter scale. Evaluating several perturbation values can help distinguish implementation errors from numerical inaccuracies associated with finite-difference approximations.

The comparison between analytical and numerical gradients should account for both absolute and relative differences. Absolute error measures the magnitude of the difference between two gradient values, while relative error evaluates that difference in relation to their magnitudes. Relative comparisons are particularly useful when parameter gradients vary substantially across different layers or computational operations.

A commonly used element-wise relative error expression is \|gₐ − gₙ\|/max(δ, \|gₐ\| + \|gₙ\|), where gₐ represents the analytical gradient, gₙ represents the numerical gradient, and δ is a small positive constant that prevents division by zero. Combining this measure with an absolute error tolerance provides a more reliable comparison when both gradient values are close to zero.

Gradient checking should not rely on a universal numerical threshold. Acceptable error levels depend on floating-point precision, function smoothness, perturbation magnitude, and the complexity of the computation. For simple differentiable operations evaluated in double precision, relative errors below 0.000001 may indicate strong agreement, although more complex operations can require different tolerances.

Nondifferentiable activation functions require special consideration during numerical gradient verification. The Rectified Linear Unit is not differentiable at zero, and its central difference approximation may disagree with the derivative convention selected by the framework. Such disagreement does not necessarily indicate an implementation error because a unique analytical derivative does not exist at that point.

Gradient checking should therefore use input values that avoid nondifferentiable boundaries whenever ordinary derivative comparisons are performed. For ReLU, test inputs can be selected sufficiently far from zero to prevent perturbations from crossing the activation boundary. Separate tests can verify whether the backward implementation follows the intended derivative convention at nondifferentiable points.

Stochastic operations can also interfere with numerical gradient estimation. Dropout, random data augmentation, and other randomized transformations may produce different outputs during successive forward evaluations, even when parameter values remain unchanged. Gradient checking requires deterministic behavior, which can be achieved by disabling stochastic operations or preserving and restoring their random states.

Stateful computational modules introduce additional verification challenges. Batch normalization, for example, may update running statistics during forward execution. If these statistics change between positive and negative perturbation evaluations, the numerical comparison may become inconsistent. Internal state should therefore be preserved or controlled while maintaining the intended forward and backward computation semantics.

Gradient checking is especially valuable when validating computation graphs containing branching structures and shared parameters. Numerical differentiation measures the complete influence of a parameter on the final objective, regardless of the number of computational paths involved. Consequently, discrepancies can reveal missing gradient contributions, incorrect accumulation behavior, or errors in reverse topological traversal.

When implementing gradient checking with NumPy, analytical gradient buffers should be copied before numerical evaluation begins. Individual parameter elements can be accessed through multidimensional indices, temporarily perturbed, and restored after evaluation. Numerical gradients can be stored in separate arrays, allowing direct comparisons without overwriting the original analytical gradient information.

Because central difference gradient checking requires two additional forward evaluations for every tested parameter element, its computational cost increases with the number of parameters. Exhaustively checking a large neural network may therefore become impractical. Small test networks, individual layer tests, and randomly selected parameter elements provide efficient alternatives during framework development.

Directional gradient checking offers another verification strategy for high-dimensional parameter spaces. Instead of perturbing individual parameter elements, the entire parameter vector is perturbed along a selected direction. The numerical directional derivative is then compared with the inner product between the analytical gradient and that direction, reducing the number of required forward evaluations.

A comprehensive verification strategy should include both isolated layer tests and end-to-end network tests. Individual tests can identify incorrect matrix transpositions, broadcasting reductions, and activation derivatives, while complete network tests evaluate whether these operations interact correctly. Different tensor dimensions and batch sizes should also be tested to expose hidden implementation assumptions.

Ultimately, gradient checking establishes an independent connection between mathematical differentiation and executable neural network implementations. By comparing analytical derivatives against controlled numerical approximations, developers can identify errors before introducing optimization algorithms and full training loops. This verification mechanism completes the foundation of reliable forward and backward computation within a neural network framework developed from scratch.

기울기 검증(Gradient Checking)은 역전파(Backpropagation)를 통해 계산된 도함수(Derivative)가 수학적으로 정확한지를 판단하기 위해 사용되는 체계적인 검증 기법(Systematic Verification Technique)이다. 신경망을 처음부터 개발(From Scratch)할 때 미분 표현식(Derivative Expression), 텐서 연산(Tensor Operation), 기울기 누적(Gradient Accumulation)에서 발생하는 사소한 오류조차 성공적인 학습을 방해할 수 있다. 기울기 검증은 수동으로 구현된 역전파 연산(Backward Operation)을 평가할 수 있는 독립적인 수치적 참조 기준(Numerical Reference)을 제공한다.

기울기 검증의 기본 원리(Fundamental Principle)는 해석적 기울기(Analytical Gradient)와 수치적 기울기(Numerical Gradient)를 비교하는 것이다. 해석적 기울기는 미분 규칙(Differentiation Rule)을 적용하고 계산 그래프(Computation Graph)를 통해 미분 정보(Derivative Information)를 전달함으로써 얻을 수 있다. 수치적 기울기는 개별 입력 변수(Input Variable) 또는 학습 가능한 매개변수(Trainable Parameter)의 작은 변화가 최종 스칼라 목적 함수(Final Scalar Objective)의 값에 어떠한 영향을 미치는지를 관찰하여 추정한다.

θ가 학습 가능한 매개변수를 나타내는 스칼라 손실 함수(Scalar Loss Function) L(θ)를 고려해 보자. 해석적 기울기는 ∂L/∂θ로 표현되며, 해당 매개변수에 대한 손실의 순간 변화율(Instantaneous Rate of Change)을 설명한다. 수치적 근사(Numerical Approximation)는 θ의 원래 값보다 약간 크거나 작은 매개변수 값에서 손실을 평가함으로써 이러한 도함수를 추정한다.

가장 단순한 수치 미분 기법(Numerical Differentiation Technique) 중 하나는 전진 차분법(Forward Difference Method)이다. 작은 양의 섭동(Positive Perturbation) ε이 주어지면 도함수는 [L(θ + ε) − L(θ)]/ε로 근사할 수 있다. 이러한 표현식은 구현하기 간단하지만, 충분히 매끄러운 함수(Smooth Function)의 경우 근사 오차(Approximation Error)가 일반적으로 ε에 비례하므로 다른 방법보다 정확도가 낮다.

중앙 차분법(Central Difference Method)은 원래 매개변수 값의 양쪽에서 목적 함수를 평가함으로써 더욱 정확한 수치적 근사를 제공한다. 해당 표현식은 [L(θ + ε) − L(θ − ε)]/(2ε)이다. 충분히 매끄러운 함수의 경우 주요 절단 오차(Leading Truncation Error)는 ε²에 비례하므로 중앙 차분법은 수동으로 구현된 신경망 기울기(Neural Network Gradient)를 검증하는 데 특히 적합하다.

L(θ) = θ²으로 정의되는 단순한 스칼라 함수(Scalar Function)를 고려해 보자. 해당 함수의 해석적 도함수(Analytical Derivative)는 ∂L/∂θ = 2θ이다. θ = 3인 경우 해석적 기울기는 6이 된다. ε = 0.0001이라는 섭동을 사용하면 3.0001의 제곱값에서 2.9999의 제곱값을 뺀 후 결과를 0.0002로 나누어 수치적 기울기를 추정할 수 있으며, 그 결과는 약 6이 된다.

이러한 예제는 단일 스칼라 변수(Single Scalar Variable)를 포함하지만, 동일한 원리는 다차원 매개변수 텐서(Multidimensional Parameter Tensor)를 포함하는 신경망에도 적용된다. 다른 모든 요소를 변경하지 않은 상태에서 각각의 매개변수 요소(Parameter Element)에 독립적으로 섭동을 가할 수 있다. 결과로 발생하는 스칼라 손실(Scalar Loss)의 변화는 해당 매개변수 요소와 관련된 편도함수(Partial Derivative)의 수치적 추정값(Numerical Estimate)을 제공한다.

가중치 행렬(Weight Matrix) W의 경우 기울기 검증은 개별 요소 Wᵢⱼ의 값을 일시적으로 ε만큼 증가시키거나 감소시켜 평가한다. 대응하는 손실 값(Loss Value)은 수치적 도함수(Numerical Derivative)를 계산하는 데 사용되며, 이러한 도함수는 W와 동일한 차원(Dimension)을 가진 행렬에 저장된다. 이후 해당 행렬은 역전파 연산에서 생성된 해석적 가중치 기울기(Analytical Weight Gradient)와 직접 비교할 수 있다.

완전한 기울기 검증 절차(Gradient Checking Procedure)는 고정된 입력 샘플(Input Sample), 목표 값(Target Value), 모델 매개변수(Model Parameter)의 집합을 설정하는 것으로 시작된다. 프레임워크는 일반적인 순전파(Forward Pass)를 수행하고 스칼라 손실을 계산한 후 역전파를 실행하여 해석적 기울기를 얻는다. 이러한 기울기는 매개변수 텐서(Parameter Tensor)에 수치적 섭동(Numerical Perturbation)을 도입하기 전에 보존되어야 한다.

수치적 기울기 계산(Numerical Gradient Calculation) 과정에서 선택된 각각의 매개변수 요소는 일시적으로 두 번 변경된다. 첫 번째 변경은 원래 값을 ε만큼 증가시키며, 두 번째 변경은 동일한 크기만큼 감소시킨다. 각각의 변경 이후 새로운 순전파와 손실 평가(Loss Evaluation)가 수행된다. 수치적 도함수가 계산되면 원래 매개변수 값(Original Parameter Value)을 반드시 복원해야 한다.

섭동 과정(Perturbation Process)은 최적화기 갱신(Optimizer Update)을 발생시키거나 다른 학습 가능한 매개변수를 의도하지 않게 변경해서는 안 된다. 수치 미분(Numerical Differentiation)은 다른 조건이 변경되지 않은 매개변수 구성(Parameter Configuration) 내부의 인접 지점(Neighboring Point)에서 목적 함수가 평가된다고 가정한다. 추가적인 매개변수 변경(Parameter Modification)은 손실에 관련 없는 변화를 도입하여 결과로 얻어진 기울기 근사(Gradient Approximation)를 무효화할 수 있다.

섭동 크기(Perturbation Magnitude) ε의 선택에는 신중한 고려가 필요하다. ε이 지나치게 크면 평가 구간(Evaluation Interval) 전체에서 함수가 크게 변화하기 때문에 수치적 근사가 국소 도함수(Local Derivative)를 정확하게 표현하지 못할 수 있다. 반대로 ε이 지나치게 작으면 부동소수점 반올림 오차(Floating-point Rounding Error)와 상쇄 오차(Cancellation Error)가 계산된 두 손실 값 사이의 차이를 지배할 수 있다.

배정밀도 부동소수점 값(Double-precision Floating-point Value)을 사용하여 기울기 검증을 수행하는 경우 0.00001에 가까운 섭동 크기가 유용한 출발점을 제공하는 경우가 많다. 그러나 모든 수학적 함수(Mathematical Function) 또는 매개변수 스케일(Parameter Scale)에 대해 최적인 단일 섭동 크기는 존재하지 않는다. 여러 섭동 값을 평가하면 구현 오류(Implementation Error)와 유한 차분 근사(Finite-difference Approximation)에서 발생하는 수치적 부정확성(Numerical Inaccuracy)을 구분하는 데 도움이 된다.

해석적 기울기와 수치적 기울기 사이의 비교는 절대 차이(Absolute Difference)와 상대 차이(Relative Difference)를 모두 고려해야 한다. 절대 오차(Absolute Error)는 두 기울기 값 사이의 차이 크기를 측정하는 반면, 상대 오차(Relative Error)는 두 기울기의 크기와 관련하여 해당 차이를 평가한다. 상대적 비교(Relative Comparison)는 서로 다른 계층(Layer) 또는 계산 연산(Computational Operation)에 걸쳐 매개변수 기울기(Parameter Gradient)의 크기가 상당히 달라지는 경우 특히 유용하다.

일반적으로 사용되는 요소별 상대 오차 표현식(Element-wise Relative Error Expression)은 \|gₐ − gₙ\|/max(δ, \|gₐ\| + \|gₙ\|)이다. 여기서 gₐ는 해석적 기울기를 나타내고, gₙ은 수치적 기울기를 나타내며, δ는 0으로 나누는 연산(Division by Zero)을 방지하기 위한 작은 양의 상수(Positive Constant)이다. 이러한 측정값을 절대 오차 허용 범위(Absolute Error Tolerance)와 결합하면 두 기울기 값이 모두 0에 가까운 경우 더욱 신뢰할 수 있는 비교를 수행할 수 있다.

기울기 검증은 보편적인 수치적 임계값(Universal Numerical Threshold)에 의존해서는 안 된다. 허용 가능한 오차 수준(Acceptable Error Level)은 부동소수점 정밀도(Floating-point Precision), 함수의 매끄러움(Function Smoothness), 섭동 크기, 계산의 복잡성(Computational Complexity)에 따라 달라진다. 배정밀도(Double Precision)로 평가되는 단순한 미분 가능 연산(Differentiable Operation)의 경우 0.000001 미만의 상대 오차는 높은 일치도(Strong Agreement)를 나타낼 수 있지만, 더욱 복잡한 연산에는 서로 다른 허용 오차(Tolerance)가 필요할 수 있다.

미분 불가능한 활성화 함수(Nondifferentiable Activation Function)는 수치적 기울기 검증(Numerical Gradient Verification) 과정에서 특별한 고려가 필요하다. 정류 선형 유닛(Rectified Linear Unit, ReLU)은 0에서 미분 가능하지 않으며, 중앙 차분 근사(Central Difference Approximation)는 프레임워크에서 선택한 도함수 규약(Derivative Convention)과 일치하지 않을 수 있다. 해당 지점에는 유일한 해석적 도함수가 존재하지 않으므로 이러한 불일치(Disagreement)가 반드시 구현 오류를 의미하는 것은 아니다.

따라서 일반적인 도함수 비교(Derivative Comparison)를 수행할 때 기울기 검증은 미분 불가능 경계(Nondifferentiable Boundary)를 피하는 입력값을 사용해야 한다. ReLU의 경우 섭동이 활성화 경계(Activation Boundary)를 넘어가지 않도록 0에서 충분히 떨어진 테스트 입력값(Test Input Value)을 선택할 수 있다. 별도의 테스트를 통해 역전파 구현(Backward Implementation)이 미분 불가능 지점(Nondifferentiable Point)에서 의도된 도함수 규약을 따르는지 검증할 수 있다.

확률적 연산(Stochastic Operation) 역시 수치적 기울기 추정(Numerical Gradient Estimation)을 방해할 수 있다. 드롭아웃(Dropout), 무작위 데이터 증강(Random Data Augmentation), 기타 무작위 변환(Randomized Transformation)은 매개변수 값이 변경되지 않더라도 연속적인 순전파 평가(Forward Evaluation)에서 서로 다른 출력을 생성할 수 있다. 기울기 검증에는 결정론적 동작(Deterministic Behavior)이 필요하며, 이는 확률적 연산을 비활성화하거나 해당 난수 상태(Random State)를 보존하고 복원함으로써 달성할 수 있다.

상태 유지형 계산 모듈(Stateful Computational Module)은 추가적인 검증 과제(Verification Challenge)를 발생시킨다. 예를 들어 배치 정규화(Batch Normalization)는 순전파 실행 과정에서 이동 통계량(Running Statistics)을 갱신할 수 있다. 양의 섭동 평가(Positive Perturbation Evaluation)와 음의 섭동 평가(Negative Perturbation Evaluation) 사이에서 이러한 통계량이 변경되면 수치적 비교(Numerical Comparison)의 일관성이 저하될 수 있다. 따라서 의도된 순전파 및 역전파 계산 의미론(Computation Semantics)을 유지하면서 내부 상태(Internal State)를 보존하거나 제어해야 한다.

기울기 검증은 분기 구조(Branching Structure)와 공유 매개변수(Shared Parameter)를 포함하는 계산 그래프를 검증할 때 특히 유용하다. 수치 미분은 관련된 계산 경로(Computational Path)의 수와 관계없이 최종 목적 함수에 대한 특정 매개변수의 전체적인 영향(Complete Influence)을 측정한다. 따라서 기울기 사이의 불일치는 누락된 기울기 기여분(Missing Gradient Contribution), 잘못된 누적 동작(Incorrect Accumulation Behavior), 역위상 순회(Reverse Topological Traversal)의 오류를 발견하는 데 도움이 될 수 있다.

NumPy를 사용하여 기울기 검증을 구현할 때는 수치적 평가(Numerical Evaluation)가 시작되기 전에 해석적 기울기 버퍼(Analytical Gradient Buffer)를 복사해야 한다. 개별 매개변수 요소는 다차원 인덱스(Multidimensional Index)를 통해 접근할 수 있으며, 일시적으로 섭동을 가한 후 평가가 완료되면 복원할 수 있다. 수치적 기울기는 별도의 배열(Separate Array)에 저장할 수 있으므로 원래 해석적 기울기 정보를 덮어쓰지 않고 직접적인 비교(Direct Comparison)를 수행할 수 있다.

중앙 차분 기울기 검증(Central Difference Gradient Checking)은 테스트되는 모든 매개변수 요소에 대해 두 번의 추가 순전파 평가(Additional Forward Evaluation)를 필요로 하므로 매개변수 수가 증가함에 따라 계산 비용(Computational Cost)이 증가한다. 따라서 대규모 신경망(Large Neural Network)의 모든 매개변수를 전수 검증(Exhaustive Checking)하는 것은 비실용적일 수 있다. 소규모 테스트 신경망(Small Test Network), 개별 계층 테스트(Individual Layer Test), 무작위로 선택된 매개변수 요소(Randomly Selected Parameter Element)는 프레임워크 개발 과정에서 효율적인 대안을 제공한다.

방향성 기울기 검증(Directional Gradient Checking)은 고차원 매개변수 공간(High-dimensional Parameter Space)을 위한 또 다른 검증 전략(Verification Strategy)을 제공한다. 개별 매개변수 요소에 섭동을 가하는 대신 전체 매개변수 벡터(Parameter Vector)에 선택된 방향을 따라 섭동을 가한다. 이후 수치적 방향 도함수(Numerical Directional Derivative)를 해석적 기울기와 해당 방향 벡터(Direction Vector) 사이의 내적(Inner Product)과 비교함으로써 필요한 순전파 평가 횟수를 줄일 수 있다.

포괄적인 검증 전략(Comprehensive Verification Strategy)은 독립적인 계층 테스트(Isolated Layer Test)와 종단 간 신경망 테스트(End-to-End Network Test)를 모두 포함해야 한다. 개별 테스트는 잘못된 행렬 전치(Matrix Transposition), 브로드캐스팅 축소 연산(Broadcasting Reduction), 활성화 함수 도함수(Activation Derivative)를 식별할 수 있으며, 전체 신경망 테스트는 이러한 연산이 서로 정확하게 상호작용하는지를 평가한다. 숨겨진 구현 가정(Hidden Implementation Assumption)을 발견하기 위해 서로 다른 텐서 차원(Tensor Dimension)과 배치 크기(Batch Size)도 테스트해야 한다.

궁극적으로 기울기 검증은 수학적 미분(Mathematical Differentiation)과 실행 가능한 신경망 구현(Executable Neural Network Implementation) 사이에 독립적인 연결 관계를 확립한다. 해석적 도함수를 통제된 수치적 근사(Controlled Numerical Approximation)와 비교함으로써 개발자는 최적화 알고리즘(Optimization Algorithm)과 전체 학습 루프(Full Training Loop)를 도입하기 전에 오류를 식별할 수 있다. 이러한 검증 메커니즘(Verification Mechanism)은 처음부터 개발하는 신경망 프레임워크(Neural Network Framework) 내부에서 신뢰할 수 있는 순전파 및 역전파 계산(Forward and Backward Computation)을 위한 기반을 완성한다.
