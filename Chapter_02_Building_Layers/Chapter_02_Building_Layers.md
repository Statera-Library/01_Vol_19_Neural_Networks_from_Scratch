**Volume 19. Neural Networks from Scratch**


# 02. Building Layers

## 02.00 Layer Interface Design

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

A neural network layer interface defines the fundamental contract through which individual computational components interact within a deep learning framework. When building neural networks from scratch, the interface must establish consistent rules for receiving inputs, producing outputs, managing parameters, and propagating gradients. A well-designed interface transforms independent mathematical operations into reusable and composable software components.

The layer interface extends the modular layer design and base module abstraction established in the minimal framework. Rather than implementing each neural network as a collection of tightly coupled numerical operations, the framework organizes computation into independent layers with standardized behavior. This separation allows developers to construct increasingly complex architectures without repeatedly modifying the underlying training infrastructure.

The primary responsibility of a layer is to transform input tensors into output tensors according to a predefined mathematical operation. A linear layer performs an affine transformation, an activation layer introduces nonlinearity, and a normalization layer adjusts feature distributions. Although their internal computations differ substantially, these layers should expose a common external interface that enables uniform execution and integration.

The forward method represents the central entry point for layer computation. It receives an input tensor, applies the mathematical transformation associated with the layer, and returns the resulting output tensor. The method should clearly define expected input dimensions, supported data types, and output shapes. Consistent forward behavior allows the framework to execute heterogeneous layers through a unified computational pipeline.

The backward method defines how a layer participates in gradient propagation during training. It receives the gradient of the objective function with respect to the layer output and computes the corresponding gradient with respect to the layer input. When trainable parameters are present, the backward method also calculates their gradients. This interface enables the chain rule to operate systematically across multiple connected layers.

A fundamental distinction exists between trainable and non-trainable layers. Linear layers contain adjustable weights and biases, whereas activation layers such as ReLU generally perform transformations without trainable parameters. The interface should accommodate both categories without requiring special treatment from the training loop. Non-trainable layers can expose an empty parameter collection while maintaining identical forward and backward contracts.

Parameter management should be integrated directly into the layer abstraction. Each trainable layer must provide a reliable mechanism for registering, accessing, and updating its parameters. A parameter container typically associates numerical values with their corresponding gradient buffers. Standardized parameter registration allows optimizers to discover trainable variables automatically without requiring detailed knowledge of individual layer implementations.

The separation between gradient computation and parameter updates is an essential architectural principle. A layer should calculate gradients during backward propagation but should not independently determine how its parameters are updated. Optimization algorithms such as stochastic gradient descent and Adam operate externally on registered parameters. This separation makes optimization strategies interchangeable and prevents unnecessary dependencies between computational layers and optimizers.

Gradient accumulation must follow clearly defined interface semantics. When a parameter participates in multiple computational operations, its gradient contributions must be combined rather than unintentionally overwritten. The framework should also provide a standardized mechanism for resetting gradient buffers before a new accumulation cycle. Explicit gradient management prevents incorrect parameter updates and supports more advanced training configurations.

Intermediate computation caching is another important responsibility of manually differentiated layers. During forward propagation, a layer may need to retain input tensors, output tensors, activation masks, or normalization statistics required for backward computation. These cached values should remain internal to the layer or its execution context. Appropriate cache management ensures gradient correctness while minimizing unnecessary memory consumption.

The lifecycle of cached information must be explicitly controlled. A simple implementation may associate each layer instance with the most recent forward execution, assuming that backward propagation occurs before another training forward pass. More advanced implementations require separate execution contexts when layers are reused or multiple computation graphs coexist. Establishing these assumptions prevents accidental cache replacement and inconsistent gradients.

Input and output shape conventions form a critical part of the layer interface. A minimal framework commonly represents batched feature data using a two-dimensional tensor whose first dimension corresponds to the batch size and whose second dimension represents features. Layers should preserve the batch dimension unless their documented operation requires otherwise. Explicit shape conventions reduce ambiguity and simplify architectural composition.

Shape validation should occur at appropriate computational boundaries. A linear layer must verify that the input feature dimension matches its weight matrix, while normalization layers must correctly identify the dimensions over which statistics are calculated. Invalid inputs should produce informative error messages rather than silently triggering unintended broadcasting. Early validation substantially improves debugging efficiency in manually implemented neural networks.

Data type consistency also contributes to reliable layer behavior. Parameters, activations, and gradients should use compatible numerical representations throughout forward and backward computation. A NumPy-based framework may initially standardize on floating-point arrays while permitting higher precision for numerical gradient verification. Clear data type policies provide a foundation for later extensions involving mixed precision and accelerated computation.

The layer interface must distinguish persistent model state from temporary computational state. Trainable weights and biases belong to persistent state, while cached activations generally exist only during a particular execution. Some layers also maintain persistent non-trainable information, such as the running mean and variance used by batch normalization. These categories require different management, serialization, and optimization policies.

Training and evaluation modes are particularly important for layers whose behavior changes according to execution context. Dropout randomly suppresses selected activations during training but normally becomes an identity transformation during evaluation when inverted dropout is used. Batch normalization uses batch statistics during training and typically relies on accumulated running statistics during evaluation. A standardized mode interface ensures consistent behavior.

Mode management should propagate recursively through composite modules and containers. When a complete neural network switches from training to evaluation, all registered child layers must receive the corresponding mode change. Individual layers that do not depend on execution mode can retain the same computational behavior. Centralized mode propagation eliminates the need to configure every component independently during validation and inference.

Parameter initialization should occur through predictable construction or initialization procedures. A linear layer typically creates its weight matrix and optional bias vector according to its configured input and output dimensions. Initialization policies should remain configurable without altering the forward interface. Once initialized, parameters must persist across executions rather than being recreated whenever the layer receives new input data.

The sequential container demonstrates the practical value of a standardized layer interface. It stores an ordered collection of layers and passes the output of each forward operation directly into the next component. During backward propagation, it traverses the same collection in reverse order. Because every component follows the same computational contract, the container does not need to understand individual layer mathematics.

Composite layers extend this principle by combining multiple elementary operations into reusable computational blocks. A composite module may contain linear transformations, activation functions, normalization operations, and dropout mechanisms while exposing a single external interface. Recursive parameter registration and mode propagation allow these blocks to behave like ordinary layers. This design establishes the foundation for hierarchical neural network architectures.

Custom layer development should require only the implementation of clearly defined responsibilities. Developers must specify the forward transformation, provide the corresponding backward computation when manual differentiation is used, register trainable parameters, and manage any necessary internal state. The surrounding framework should handle model composition, optimization, and execution control. Such extensibility reduces implementation complexity and encourages experimentation.

Interface correctness must be evaluated independently of complete model training. Forward tests should verify numerical outputs, tensor dimensions, and expected behavior under representative inputs. Backward tests should compare analytical gradients against numerical approximations or trusted reference implementations. Stateful layers additionally require tests covering training and evaluation transitions, persistent state updates, and reproducibility under controlled random seeds.

A robust layer interface ultimately provides the architectural foundation for a complete neural network framework. It establishes a consistent relationship between mathematical transformations, software abstractions, parameter management, and gradient propagation. By maintaining explicit responsibilities and predictable execution semantics, the framework can support linear layers, activation functions, softmax, dropout, normalization, sequential containers, and custom computational modules without compromising modularity or correctness.

신경망 계층 인터페이스(Neural Network Layer Interface)는 딥러닝 프레임워크(Deep Learning Framework) 내에서 개별 연산 구성 요소(Computational Component)가 상호작용하는 기본적인 계약(Contract)을 정의한다. 신경망을 처음부터 구현할 때(From Scratch), 인터페이스는 입력 수신, 출력 생성, 매개변수 관리(Parameter Management), 기울기 전파(Gradient Propagation)에 대한 일관된 규칙을 수립해야 한다. 잘 설계된 인터페이스는 독립적인 수학적 연산을 재사용 및 조합이 가능한 소프트웨어 구성 요소로 변환한다.

계층 인터페이스(Layer Interface)는 최소 프레임워크(Minimal Framework)에서 확립된 모듈형 계층 설계(Modular Layer Design)와 기본 모듈 추상화(Base Module Abstraction)를 확장한다. 각각의 신경망을 강하게 결합된 수치 연산(Numerical Operation)의 집합으로 구현하는 대신, 프레임워크는 연산을 표준화된 동작을 가진 독립적인 계층으로 구성한다. 이러한 분리(Separation)를 통해 개발자는 기반 학습 인프라(Training Infrastructure)를 반복적으로 수정하지 않고도 점차 복잡해지는 신경망 아키텍처를 구축할 수 있다.

계층(Layer)의 주요 책임은 사전에 정의된 수학적 연산(Mathematical Operation)에 따라 입력 텐서(Input Tensor)를 출력 텐서(Output Tensor)로 변환하는 것이다. 선형 계층(Linear Layer)은 아핀 변환(Affine Transformation)을 수행하고, 활성화 계층(Activation Layer)은 비선형성(Nonlinearity)을 도입하며, 정규화 계층(Normalization Layer)은 특성 분포(Feature Distribution)를 조정한다. 내부 연산은 상당히 다르지만, 이러한 계층은 일관된 실행과 통합을 가능하게 하는 공통 외부 인터페이스(Common External Interface)를 제공해야 한다.

순전파 메서드(Forward Method)는 계층 연산의 핵심 진입점(Entry Point)을 나타낸다. 이 메서드는 입력 텐서를 수신하고, 해당 계층에 정의된 수학적 변환(Mathematical Transformation)을 적용한 후 결과 출력 텐서를 반환한다. 메서드는 예상되는 입력 차원(Input Dimension), 지원되는 데이터 유형(Data Type), 출력 형태(Output Shape)를 명확하게 정의해야 한다. 일관된 순전파 동작(Forward Behavior)은 프레임워크가 서로 다른 유형의 계층을 통합 연산 파이프라인(Unified Computational Pipeline)을 통해 실행할 수 있도록 한다.

역전파 메서드(Backward Method)는 학습 과정에서 계층이 기울기 전파(Gradient Propagation)에 참여하는 방식을 정의한다. 이 메서드는 계층 출력에 대한 목적 함수(Objective Function)의 기울기를 수신하고, 계층 입력에 대한 대응 기울기를 계산한다. 학습 가능한 매개변수(Trainable Parameter)가 존재하는 경우에는 해당 매개변수의 기울기도 계산한다. 이러한 인터페이스를 통해 연쇄 법칙(Chain Rule)이 연결된 여러 계층에 걸쳐 체계적으로 적용될 수 있다.

학습 가능한 계층(Trainable Layer)과 학습 불가능한 계층(Non-trainable Layer) 사이에는 근본적인 차이가 존재한다. 선형 계층은 조정 가능한 가중치(Weight)와 편향(Bias)을 포함하지만, ReLU와 같은 활성화 계층은 일반적으로 학습 가능한 매개변수 없이 변환을 수행한다. 인터페이스는 학습 루프(Training Loop)에서 별도의 처리를 요구하지 않고 두 가지 유형을 모두 수용해야 한다. 학습 불가능한 계층은 동일한 순전파 및 역전파 계약을 유지하면서 빈 매개변수 컬렉션(Parameter Collection)을 제공할 수 있다.

매개변수 관리(Parameter Management)는 계층 추상화(Layer Abstraction)에 직접 통합되어야 한다. 학습 가능한 각 계층은 매개변수를 등록하고 접근하며 갱신할 수 있는 신뢰성 높은 메커니즘(Mechanism)을 제공해야 한다. 매개변수 컨테이너(Parameter Container)는 일반적으로 수치 값(Numerical Value)과 이에 대응하는 기울기 버퍼(Gradient Buffer)를 연결한다. 표준화된 매개변수 등록(Parameter Registration)을 통해 최적화기(Optimizer)는 개별 계층의 세부 구현을 알지 못하더라도 학습 가능한 변수를 자동으로 탐색할 수 있다.

기울기 계산(Gradient Computation)과 매개변수 갱신(Parameter Update)의 분리는 필수적인 아키텍처 설계 원칙(Architectural Design Principle)이다. 계층은 역전파 과정에서 기울기를 계산해야 하지만, 자신의 매개변수를 어떤 방식으로 갱신할 것인지를 독립적으로 결정해서는 안 된다. 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 Adam 같은 최적화 알고리즘(Optimization Algorithm)은 등록된 매개변수에 대해 외부에서 동작한다. 이러한 분리는 최적화 전략의 교체를 가능하게 하고 연산 계층과 최적화기 사이의 불필요한 의존성(Dependency)을 방지한다.

기울기 누적(Gradient Accumulation)은 명확하게 정의된 인터페이스 의미 체계(Interface Semantics)를 따라야 한다. 하나의 매개변수가 여러 연산에 참여하는 경우, 각각의 기울기 기여분(Gradient Contribution)은 의도하지 않게 덮어쓰이지 않고 합산되어야 한다. 프레임워크는 새로운 누적 주기(Accumulation Cycle)가 시작되기 전에 기울기 버퍼를 초기화하는 표준화된 메커니즘도 제공해야 한다. 명시적인 기울기 관리(Explicit Gradient Management)는 잘못된 매개변수 갱신을 방지하고 더욱 발전된 학습 구성을 지원한다.

중간 연산 캐싱(Intermediate Computation Caching)은 수동 미분(Manual Differentiation)을 수행하는 계층의 또 다른 중요한 책임이다. 순전파 과정에서 계층은 역전파 연산에 필요한 입력 텐서, 출력 텐서, 활성화 마스크(Activation Mask), 정규화 통계량(Normalization Statistics) 등을 보존해야 할 수 있다. 이러한 캐시 값(Cached Value)은 계층 또는 해당 실행 문맥(Execution Context)의 내부에 유지되어야 한다. 적절한 캐시 관리(Cache Management)는 불필요한 메모리 소비를 최소화하면서 기울기 정확성(Gradient Correctness)을 보장한다.

캐시된 정보의 생명주기(Lifecycle)는 명시적으로 제어되어야 한다. 단순한 구현에서는 다음 학습 순전파가 실행되기 전에 역전파가 수행된다는 가정하에 각 계층 인스턴스(Layer Instance)를 가장 최근의 순전파 실행과 연결할 수 있다. 더욱 발전된 구현에서는 계층이 재사용되거나 여러 계산 그래프(Computation Graph)가 동시에 존재할 때 별도의 실행 문맥이 필요하다. 이러한 가정을 명확하게 수립하면 의도하지 않은 캐시 교체(Cache Replacement)와 일관되지 않은 기울기 계산을 방지할 수 있다.

입력 및 출력 형태 규약(Input and Output Shape Convention)은 계층 인터페이스의 핵심적인 부분을 구성한다. 최소 프레임워크는 일반적으로 배치 단위 특성 데이터(Batched Feature Data)를 이차원 텐서(Two-dimensional Tensor)로 표현하며, 첫 번째 차원은 배치 크기(Batch Size), 두 번째 차원은 특성(Feature)을 나타낸다. 계층은 문서화된 연산에서 별도로 요구하지 않는 한 배치 차원(Batch Dimension)을 유지해야 한다. 명시적인 형태 규약(Shape Convention)은 모호성을 줄이고 아키텍처 조합(Architectural Composition)을 단순화한다.

형태 검증(Shape Validation)은 적절한 연산 경계(Computational Boundary)에서 수행되어야 한다. 선형 계층은 입력 특성 차원(Input Feature Dimension)이 가중치 행렬(Weight Matrix)과 일치하는지 확인해야 하며, 정규화 계층은 통계량을 계산할 차원을 정확하게 식별해야 한다. 유효하지 않은 입력은 의도하지 않은 브로드캐스팅(Broadcasting)을 조용히 발생시키는 대신 충분한 정보를 제공하는 오류 메시지(Error Message)를 생성해야 한다. 조기 검증(Early Validation)은 직접 구현한 신경망의 디버깅 효율성(Debugging Efficiency)을 크게 향상시킨다.

데이터 유형 일관성(Data Type Consistency) 역시 신뢰성 높은 계층 동작에 기여한다. 매개변수, 활성화 값(Activation), 기울기는 순전파와 역전파 연산 전반에서 서로 호환되는 수치 표현(Numerical Representation)을 사용해야 한다. NumPy 기반 프레임워크는 초기 단계에서 부동소수점 배열(Floating-point Array)을 표준으로 사용하면서 수치적 기울기 검증(Numerical Gradient Verification)을 위해 더 높은 정밀도를 허용할 수 있다. 명확한 데이터 유형 정책(Data Type Policy)은 향후 혼합 정밀도(Mixed Precision)와 가속 연산(Accelerated Computation)을 포함하는 확장의 기반을 제공한다.

계층 인터페이스는 영속적 모델 상태(Persistent Model State)와 임시 연산 상태(Temporary Computational State)를 구분해야 한다. 학습 가능한 가중치와 편향은 영속적 상태에 속하지만, 캐시된 활성화 값은 일반적으로 특정 실행 과정에서만 존재한다. 일부 계층은 배치 정규화(Batch Normalization)에 사용되는 이동 평균(Running Mean)과 이동 분산(Running Variance)처럼 영속적이지만 학습되지 않는 정보도 유지한다. 이러한 상태 범주는 서로 다른 관리, 직렬화(Serialization), 최적화 정책(Optimization Policy)을 요구한다.

학습 모드(Training Mode)와 평가 모드(Evaluation Mode)는 실행 문맥에 따라 동작이 달라지는 계층에서 특히 중요하다. 드롭아웃(Dropout)은 학습 중에 선택된 활성화 값을 무작위로 억제하지만, 역방향 드롭아웃(Inverted Dropout)을 사용하는 경우 평가 중에는 일반적으로 항등 변환(Identity Transformation)이 된다. 배치 정규화는 학습 중에 배치 통계량(Batch Statistics)을 사용하고 평가 중에는 일반적으로 누적된 이동 통계량(Running Statistics)을 사용한다. 표준화된 모드 인터페이스(Mode Interface)는 일관된 동작을 보장한다.

모드 관리(Mode Management)는 복합 모듈(Composite Module)과 컨테이너(Container)를 통해 재귀적으로 전파되어야 한다. 전체 신경망이 학습 모드에서 평가 모드로 전환되면 등록된 모든 하위 계층(Child Layer)은 이에 대응하는 모드 변경을 전달받아야 한다. 실행 모드에 의존하지 않는 개별 계층은 동일한 연산 동작을 유지할 수 있다. 중앙 집중식 모드 전파(Centralized Mode Propagation)는 검증(Validation) 및 추론(Inference) 과정에서 모든 구성 요소를 개별적으로 설정해야 하는 필요성을 제거한다.

매개변수 초기화(Parameter Initialization)는 예측 가능한 생성 또는 초기화 절차(Initialization Procedure)를 통해 수행되어야 한다. 선형 계층은 일반적으로 설정된 입력 및 출력 차원에 따라 가중치 행렬과 선택적인 편향 벡터(Bias Vector)를 생성한다. 초기화 정책(Initialization Policy)은 순전파 인터페이스를 변경하지 않고도 설정할 수 있어야 한다. 매개변수는 일단 초기화되면 계층이 새로운 입력 데이터를 수신할 때마다 다시 생성되지 않고 여러 실행에 걸쳐 지속적으로 유지되어야 한다.

순차 컨테이너(Sequential Container)는 표준화된 계층 인터페이스의 실질적인 가치를 보여준다. 순차 컨테이너는 순서가 지정된 계층 컬렉션(Ordered Layer Collection)을 저장하고, 각 순전파 연산의 출력을 다음 구성 요소의 입력으로 직접 전달한다. 역전파 과정에서는 동일한 컬렉션을 역순(Reverse Order)으로 순회한다. 모든 구성 요소가 동일한 연산 계약(Computational Contract)을 따르기 때문에 컨테이너는 개별 계층의 수학적 연산을 이해할 필요가 없다.

복합 계층(Composite Layer)은 여러 기본 연산(Elementary Operation)을 재사용 가능한 연산 블록(Computational Block)으로 결합함으로써 이러한 원칙을 확장한다. 복합 모듈은 선형 변환(Linear Transformation), 활성화 함수(Activation Function), 정규화 연산(Normalization Operation), 드롭아웃 메커니즘(Dropout Mechanism)을 포함하면서 단일 외부 인터페이스를 제공할 수 있다. 재귀적 매개변수 등록(Recursive Parameter Registration)과 모드 전파(Mode Propagation)를 통해 이러한 블록은 일반적인 계층처럼 동작할 수 있다. 이러한 설계는 계층적 신경망 아키텍처(Hierarchical Neural Network Architecture)의 기반을 확립한다.

사용자 정의 계층 개발(Custom Layer Development)은 명확하게 정의된 책임을 구현하는 것만으로 가능해야 한다. 개발자는 순전파 변환(Forward Transformation)을 정의하고, 수동 미분을 사용하는 경우 이에 대응하는 역전파 연산(Backward Computation)을 제공하며, 학습 가능한 매개변수를 등록하고 필요한 내부 상태(Internal State)를 관리해야 한다. 이를 둘러싼 프레임워크는 모델 조합(Model Composition), 최적화(Optimization), 실행 제어(Execution Control)를 담당해야 한다. 이러한 확장성(Extensibility)은 구현 복잡성을 줄이고 다양한 실험을 촉진한다.

인터페이스 정확성(Interface Correctness)은 전체 모델 학습과 독립적으로 평가되어야 한다. 순전파 테스트(Forward Test)는 대표적인 입력에 대한 수치적 출력(Numerical Output), 텐서 차원(Tensor Dimension), 예상 동작을 검증해야 한다. 역전파 테스트(Backward Test)는 해석적 기울기(Analytical Gradient)를 수치적 근사(Numerical Approximation) 또는 신뢰할 수 있는 참조 구현(Reference Implementation)과 비교해야 한다. 상태 유지 계층(Stateful Layer)은 추가적으로 학습 및 평가 모드 전환, 영속적 상태 갱신, 제어된 난수 시드(Random Seed) 환경에서의 재현성(Reproducibility)을 검증하는 테스트를 필요로 한다.

견고한 계층 인터페이스(Robust Layer Interface)는 궁극적으로 완전한 신경망 프레임워크의 아키텍처 기반(Architectural Foundation)을 제공한다. 이는 수학적 변환, 소프트웨어 추상화(Software Abstraction), 매개변수 관리, 기울기 전파 사이의 일관된 관계를 확립한다. 명시적인 책임(Explicit Responsibility)과 예측 가능한 실행 의미 체계(Execution Semantics)를 유지함으로써 프레임워크는 모듈성(Modularity)이나 정확성(Correctness)을 저해하지 않고 선형 계층, 활성화 함수, 소프트맥스(Softmax), 드롭아웃, 정규화, 순차 컨테이너, 사용자 정의 연산 모듈(Custom Computational Module)을 지원할 수 있다.

## 02.01 Linear Layer [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

The linear layer is one of the most fundamental computational components in neural networks. It transforms input features into output representations through a learnable affine operation consisting of matrix multiplication and bias addition. When implementing neural networks from scratch, the linear layer provides an essential starting point for understanding parameter management, tensor operations, forward computation, and backward gradient propagation.

Although commonly called a linear layer, its mathematical operation is technically an affine transformation when a bias term is included. Given an input tensor X, a weight matrix W, and a bias vector b, the output is calculated as Y = XW + b. The weight matrix determines how input features contribute to output features, while the bias vector introduces an adjustable offset that increases the representational flexibility of the transformation.

The dimensional structure of a linear layer is determined by the number of input and output features. If the input contains N samples with D input features, the input matrix has the shape (N, D). For a layer producing M output features, the weight matrix has the shape (D, M), and the bias vector has the shape (M,). The resulting output matrix has the shape (N, M), preserving the batch dimension while transforming the feature dimension.

A linear layer should follow the standardized layer interface established within the minimal neural network framework. Its constructor defines the input dimension, output dimension, initialization strategy, and optional bias configuration. The forward method performs the affine transformation, while the backward method calculates gradients. Parameter registration enables external optimizers to discover and update the layer\'s trainable variables.

Weight initialization plays an important role in determining the initial behavior of a linear layer. Initializing all weights to zero can prevent neurons in equivalent positions from learning distinct representations because they may receive identical gradients. Random initialization breaks this symmetry and enables different output units to develop specialized feature transformations. The scale of the initial weights must also be carefully controlled.

Common initialization strategies include Xavier initialization and He initialization. Xavier initialization attempts to preserve the variance of signals across layers and is frequently associated with sigmoid and tanh activation functions. He initialization accounts for the behavior of rectified activation functions such as ReLU. A from-scratch framework should allow initialization strategies to be selected without changing the fundamental linear layer interface.

Bias initialization is generally simpler than weight initialization. Bias values are commonly initialized to zero because randomly initialized weights already provide the symmetry-breaking mechanism required for learning. Each output feature receives its own bias parameter, allowing the layer to shift its output independently of the input values. Bias parameters should remain optional to accommodate architectures where subsequent normalization makes them unnecessary.

The forward computation of a linear layer should be implemented using vectorized matrix operations rather than explicit loops over individual samples and neurons. NumPy provides efficient matrix multiplication routines that process an entire batch simultaneously. Broadcasting allows the bias vector to be added to every row of the output matrix without explicitly constructing repeated copies, improving computational efficiency and reducing memory overhead.

During forward propagation, the layer must retain the input tensor or an appropriate reference to it for subsequent backward computation. The input is required because the gradient of the weight matrix depends on the original feature values. This cached information belongs to the temporary execution state rather than the persistent model parameters. Its lifecycle should follow the caching rules established by the framework\'s layer interface.

Backward propagation begins when the linear layer receives an upstream gradient representing the derivative of the objective function with respect to its output. If this gradient is denoted by G, its shape must correspond to the output tensor shape (N, M). The backward method uses this information to calculate gradients with respect to the input tensor, weight matrix, and bias vector through the application of the chain rule.

The gradient with respect to the input tensor is calculated as dX = GWᵀ, where Wᵀ represents the transpose of the weight matrix. This operation transforms the upstream gradient from the output feature space back into the original input feature space. The resulting gradient has the shape (N, D), allowing it to be passed directly to the preceding layer during backward propagation without additional dimensional adjustments.

The gradient with respect to the weight matrix is calculated as dW = XᵀG, where Xᵀ represents the transpose of the cached input matrix. This operation combines the contributions of all samples in the current batch. Each element of the resulting gradient describes how a particular weight influences the objective function. The weight gradient has the same shape as the original weight matrix, namely (D, M).

The gradient with respect to the bias vector is obtained by summing the upstream gradient across the batch dimension. Because the same bias value is added to every sample associated with a particular output feature, its derivative accumulates contributions from all samples. The resulting bias gradient has the shape (M,). If bias is disabled, the layer should omit both the bias parameter and its corresponding gradient computation.

Gradient scaling must remain consistent with the reduction policy of the loss function. If the loss function calculates the mean loss across a batch and its backward method already incorporates the corresponding scaling factor, the linear layer should not divide its gradients by the batch size again. Repeated averaging would incorrectly reduce gradient magnitudes and could substantially slow or destabilize the learning process.

The linear layer must maintain a clear separation between gradient computation and parameter optimization. Its backward method calculates and stores gradients but does not directly modify weights or biases. An external optimizer retrieves registered parameters and applies an update rule such as stochastic gradient descent or Adam. This separation allows the same linear layer implementation to support different optimization strategies without internal modification.

Parameter containers provide a structured mechanism for associating each trainable numerical array with its corresponding gradient buffer. A linear layer typically registers its weight matrix and optional bias vector through this abstraction. Gradient buffers should support accumulation and explicit resetting. When a parameter contributes to multiple computations, the framework must preserve all valid gradient contributions before the optimizer performs an update.

Input validation is particularly important when implementing linear layers without the protection of mature deep learning frameworks. The layer should verify that the input feature dimension matches the configured input size and that the upstream gradient matches the expected output shape. Clear validation errors help identify incorrect tensor dimensions, incompatible model configurations, and unintended broadcasting before they propagate through the network.

Numerical stability should also be considered during linear layer implementation. Large input values or excessively large weights can produce outputs with extreme magnitudes, potentially leading to unstable activation values or exploding gradients. Appropriate initialization, input normalization, and consistent floating-point precision help control these risks. Diagnostic mechanisms may additionally detect NaN and infinity values during computation.

The computational complexity of a linear layer depends on the batch size and the dimensions of its input and output features. For a batch containing N samples, D input features, and M output features, the dominant forward operation requires approximately N × D × M multiply-accumulate operations. Backward propagation involves matrix multiplications of comparable complexity, making efficient numerical libraries important for practical training performance.

Memory consumption is influenced by the size of the weight matrix, bias vector, gradient buffers, cached inputs, and intermediate outputs. A layer with D input features and M output features contains D × M trainable weights and, when enabled, M bias parameters. Optimizers that maintain additional state, such as momentum or adaptive gradient statistics, increase the overall memory requirements associated with these parameters.

Linear layers become substantially more expressive when combined with nonlinear activation functions. A sequence of affine transformations without intervening nonlinear operations remains equivalent to a single affine transformation, regardless of network depth. Introducing activation functions such as ReLU, sigmoid, or tanh allows multiple linear layers to construct complex nonlinear mappings and learn hierarchical representations from data.

Within a sequential container, linear layers can be combined with activation, dropout, and normalization layers through a consistent computational interface. The output dimension of one layer must match the input dimension expected by the next component. During backward propagation, each layer receives gradients from its successor and returns gradients to its predecessor, enabling systematic end-to-end learning across the entire architecture.

Testing a linear layer should begin with small, deterministic numerical examples. Manually selected inputs, weights, and biases allow expected outputs to be calculated independently and compared with the implemented forward method. Backward correctness should be verified through numerical gradient checking, which approximates derivatives using small parameter perturbations and compares them with the analytical gradients produced by the layer.

Additional tests should cover different batch sizes, input dimensions, output dimensions, initialization strategies, and configurations with or without bias. Repeated forward and backward executions should verify that parameters remain persistent, cached information is managed correctly, and gradient accumulation follows the intended policy. Comparisons with established deep learning frameworks can provide further confidence in numerical correctness and interface compatibility.

The linear layer ultimately serves as a reference implementation for more advanced computational modules. Its relatively simple mathematical structure exposes the essential relationship between tensor transformations, trainable parameters, gradient computation, and external optimization. By implementing and validating these responsibilities carefully, developers establish a reliable foundation for constructing multilayer perceptrons, classification networks, regression models, and increasingly sophisticated neural network architectures from scratch.

선형 계층(Linear Layer)은 신경망(Neural Network)에서 가장 기본적인 연산 구성 요소(Computational Component) 중 하나이다. 선형 계층은 행렬 곱셈(Matrix Multiplication)과 편향 덧셈(Bias Addition)으로 구성된 학습 가능한 아핀 연산(Affine Operation)을 통해 입력 특성(Input Feature)을 출력 표현(Output Representation)으로 변환한다. 신경망을 처음부터 구현할 때(From Scratch), 선형 계층은 매개변수 관리(Parameter Management), 텐서 연산(Tensor Operation), 순전파 연산(Forward Computation), 역방향 기울기 전파(Backward Gradient Propagation)를 이해하기 위한 필수적인 출발점을 제공한다.

일반적으로 선형 계층이라고 부르지만, 편향 항(Bias Term)이 포함된 경우 수학적으로는 아핀 변환(Affine Transformation)에 해당한다. 입력 텐서(Input Tensor) X, 가중치 행렬(Weight Matrix) W, 편향 벡터(Bias Vector) b가 주어지면 출력은 Y = XW + b로 계산된다. 가중치 행렬은 입력 특성이 출력 특성(Output Feature)에 기여하는 방식을 결정하며, 편향 벡터는 조정 가능한 오프셋(Offset)을 도입하여 변환의 표현 유연성(Representational Flexibility)을 향상시킨다.

선형 계층의 차원 구조(Dimensional Structure)는 입력 특성과 출력 특성의 개수에 의해 결정된다. 입력이 D개의 입력 특성을 가진 N개의 샘플(Sample)을 포함하는 경우, 입력 행렬(Input Matrix)의 형태(Shape)는 (N, D)가 된다. M개의 출력 특성을 생성하는 계층에서 가중치 행렬의 형태는 (D, M)이며, 편향 벡터의 형태는 (M,)이다. 결과 출력 행렬(Output Matrix)의 형태는 (N, M)이 되며, 배치 차원(Batch Dimension)을 유지하면서 특성 차원(Feature Dimension)을 변환한다.

선형 계층은 최소 신경망 프레임워크(Minimal Neural Network Framework)에서 확립된 표준화된 계층 인터페이스(Standardized Layer Interface)를 따라야 한다. 생성자(Constructor)는 입력 차원(Input Dimension), 출력 차원(Output Dimension), 초기화 전략(Initialization Strategy), 선택적 편향 설정(Optional Bias Configuration)을 정의한다. 순전파 메서드(Forward Method)는 아핀 변환을 수행하고, 역전파 메서드(Backward Method)는 기울기를 계산한다. 매개변수 등록(Parameter Registration)을 통해 외부 최적화기(External Optimizer)는 계층의 학습 가능한 변수를 탐색하고 갱신할 수 있다.

가중치 초기화(Weight Initialization)는 선형 계층의 초기 동작(Initial Behavior)을 결정하는 데 중요한 역할을 한다. 모든 가중치를 0으로 초기화하면 동등한 위치에 있는 뉴런(Neuron)이 동일한 기울기를 전달받을 수 있으므로 서로 다른 표현을 학습하지 못할 수 있다. 무작위 초기화(Random Initialization)는 이러한 대칭성(Symmetry)을 깨뜨리고 서로 다른 출력 유닛(Output Unit)이 특화된 특성 변환(Specialized Feature Transformation)을 발전시킬 수 있도록 한다. 초기 가중치의 크기(Scale) 역시 신중하게 제어되어야 한다.

대표적인 초기화 전략에는 자비에 초기화(Xavier Initialization)와 He 초기화(He Initialization)가 포함된다. 자비에 초기화는 계층 전반에서 신호의 분산(Signal Variance)을 유지하는 것을 목표로 하며, 일반적으로 시그모이드(Sigmoid) 및 하이퍼볼릭 탄젠트(Tanh) 활성화 함수(Activation Function)와 관련된다. He 초기화는 ReLU와 같은 정류형 활성화 함수(Rectified Activation Function)의 동작 특성을 고려한다. 처음부터 구현하는 프레임워크는 기본적인 선형 계층 인터페이스를 변경하지 않고 초기화 전략을 선택할 수 있도록 해야 한다.

편향 초기화(Bias Initialization)는 일반적으로 가중치 초기화보다 단순하다. 무작위로 초기화된 가중치가 이미 학습에 필요한 대칭성 파괴 메커니즘(Symmetry-breaking Mechanism)을 제공하기 때문에 편향 값은 일반적으로 0으로 초기화된다. 각 출력 특성은 독립적인 편향 매개변수(Bias Parameter)를 가지며, 이를 통해 계층은 입력 값과 독립적으로 출력을 이동시킬 수 있다. 후속 정규화(Subsequent Normalization)로 인해 편향이 불필요한 아키텍처도 수용할 수 있도록 편향 매개변수는 선택적으로 사용 가능해야 한다.

선형 계층의 순전파 연산(Forward Computation)은 개별 샘플과 뉴런을 순회하는 명시적 반복문(Explicit Loop) 대신 벡터화된 행렬 연산(Vectorized Matrix Operation)을 사용하여 구현해야 한다. NumPy는 전체 배치를 동시에 처리하는 효율적인 행렬 곱셈 루틴(Matrix Multiplication Routine)을 제공한다. 브로드캐스팅(Broadcasting)을 사용하면 반복적인 복사본을 명시적으로 생성하지 않고도 출력 행렬의 모든 행에 편향 벡터를 더할 수 있으므로 연산 효율성(Computational Efficiency)이 향상되고 메모리 오버헤드(Memory Overhead)가 감소한다.

순전파(Forward Propagation) 과정에서 계층은 후속 역전파 연산(Backward Computation)을 위해 입력 텐서 또는 이에 대한 적절한 참조(Reference)를 보존해야 한다. 가중치 행렬의 기울기(Gradient)는 원래의 특성 값에 의존하므로 입력 정보가 필요하다. 이러한 캐시 정보(Cached Information)는 영속적 모델 매개변수(Persistent Model Parameter)가 아닌 임시 실행 상태(Temporary Execution State)에 속한다. 캐시 정보의 생명주기(Lifecycle)는 프레임워크의 계층 인터페이스에서 확립된 캐싱 규칙(Caching Rule)을 따라야 한다.

역전파(Backward Propagation)는 선형 계층이 자신의 출력에 대한 목적 함수(Objective Function)의 미분을 나타내는 상류 기울기(Upstream Gradient)를 수신할 때 시작된다. 이 기울기를 G라고 표현하면, 그 형태는 출력 텐서의 형태인 (N, M)과 일치해야 한다. 역전파 메서드는 이러한 정보를 사용하여 연쇄 법칙(Chain Rule)을 적용하고 입력 텐서, 가중치 행렬, 편향 벡터에 대한 각각의 기울기를 계산한다.

입력 텐서에 대한 기울기(Gradient with Respect to Input Tensor)는 dX = GWᵀ로 계산되며, 여기서 Wᵀ는 가중치 행렬의 전치 행렬(Transpose Matrix)을 나타낸다. 이러한 연산은 상류 기울기를 출력 특성 공간(Output Feature Space)에서 원래의 입력 특성 공간(Input Feature Space)으로 다시 변환한다. 결과 기울기의 형태는 (N, D)가 되므로 별도의 차원 조정(Dimensional Adjustment) 없이 역전파 과정에서 이전 계층(Preceding Layer)으로 직접 전달될 수 있다.

가중치 행렬에 대한 기울기(Gradient with Respect to Weight Matrix)는 dW = XᵀG로 계산되며, 여기서 Xᵀ는 캐시된 입력 행렬(Cached Input Matrix)의 전치 행렬을 나타낸다. 이러한 연산은 현재 배치에 포함된 모든 샘플의 기여분(Contribution)을 결합한다. 결과 기울기의 각 원소는 특정 가중치가 목적 함수에 어떠한 영향을 미치는지를 나타낸다. 가중치 기울기(Weight Gradient)는 원래 가중치 행렬과 동일한 형태인 (D, M)을 가진다.

편향 벡터에 대한 기울기(Gradient with Respect to Bias Vector)는 배치 차원에 걸쳐 상류 기울기를 합산함으로써 얻어진다. 특정 출력 특성과 관련된 모든 샘플에 동일한 편향 값이 더해지기 때문에 편향의 미분(Derivative)은 모든 샘플의 기여분을 누적한다. 결과 편향 기울기(Bias Gradient)의 형태는 (M,)이다. 편향 사용이 비활성화된 경우 계층은 편향 매개변수와 이에 대응하는 기울기 계산을 모두 생략해야 한다.

기울기 스케일링(Gradient Scaling)은 손실 함수(Loss Function)의 축약 정책(Reduction Policy)과 일관성을 유지해야 한다. 손실 함수가 배치 전체의 평균 손실(Mean Loss)을 계산하고 해당 역전파 메서드에 이미 대응하는 스케일링 계수(Scaling Factor)가 포함되어 있다면, 선형 계층은 기울기를 배치 크기로 다시 나누어서는 안 된다. 반복적인 평균화(Repeated Averaging)는 기울기 크기(Gradient Magnitude)를 잘못 감소시키며, 학습 과정을 크게 지연시키거나 불안정하게 만들 수 있다.

선형 계층은 기울기 계산(Gradient Computation)과 매개변수 최적화(Parameter Optimization) 사이의 명확한 분리를 유지해야 한다. 역전파 메서드는 기울기를 계산하고 저장하지만 가중치나 편향을 직접 수정하지 않는다. 외부 최적화기는 등록된 매개변수를 가져와 확률적 경사 하강법(Stochastic Gradient Descent, SGD) 또는 Adam과 같은 갱신 규칙(Update Rule)을 적용한다. 이러한 분리를 통해 동일한 선형 계층 구현은 내부 수정 없이 서로 다른 최적화 전략(Optimization Strategy)을 지원할 수 있다.

매개변수 컨테이너(Parameter Container)는 학습 가능한 각각의 수치 배열(Numerical Array)을 이에 대응하는 기울기 버퍼(Gradient Buffer)와 연결하는 구조화된 메커니즘(Structured Mechanism)을 제공한다. 선형 계층은 일반적으로 이러한 추상화(Abstraction)를 통해 가중치 행렬과 선택적 편향 벡터를 등록한다. 기울기 버퍼는 기울기 누적(Gradient Accumulation)과 명시적 초기화(Explicit Resetting)를 지원해야 한다. 하나의 매개변수가 여러 연산에 기여하는 경우 프레임워크는 최적화기가 갱신을 수행하기 전에 모든 유효한 기울기 기여분(Gradient Contribution)을 보존해야 한다.

입력 검증(Input Validation)은 성숙한 딥러닝 프레임워크(Mature Deep Learning Framework)가 제공하는 보호 메커니즘 없이 선형 계층을 구현할 때 특히 중요하다. 계층은 입력 특성 차원이 설정된 입력 크기(Input Size)와 일치하는지, 상류 기울기가 예상 출력 형태(Expected Output Shape)와 일치하는지를 검증해야 한다. 명확한 검증 오류(Validation Error)는 잘못된 텐서 차원(Tensor Dimension), 호환되지 않는 모델 구성(Model Configuration), 의도하지 않은 브로드캐스팅이 신경망 전체로 전파되기 전에 이를 식별하는 데 도움이 된다.

선형 계층을 구현할 때는 수치적 안정성(Numerical Stability)도 고려해야 한다. 큰 입력 값이나 지나치게 큰 가중치는 극단적인 크기의 출력을 생성할 수 있으며, 이는 불안정한 활성화 값(Activation Value)이나 기울기 폭발(Exploding Gradient)로 이어질 수 있다. 적절한 초기화, 입력 정규화(Input Normalization), 일관된 부동소수점 정밀도(Floating-point Precision)는 이러한 위험을 제어하는 데 도움이 된다. 진단 메커니즘(Diagnostic Mechanism)은 추가적으로 연산 과정에서 NaN(Not a Number)과 무한대(Infinity) 값을 탐지할 수 있다.

선형 계층의 연산 복잡도(Computational Complexity)는 배치 크기와 입력 및 출력 특성의 차원에 따라 결정된다. N개의 샘플, D개의 입력 특성, M개의 출력 특성을 포함하는 배치에서 지배적인 순전파 연산은 약 N × D × M회의 곱셈 누산 연산(Multiply-Accumulate Operation)을 요구한다. 역전파 역시 유사한 복잡도를 가진 행렬 곱셈을 포함하므로 효율적인 수치 연산 라이브러리(Numerical Library)는 실질적인 학습 성능(Training Performance)을 확보하는 데 중요하다.

메모리 소비(Memory Consumption)는 가중치 행렬, 편향 벡터, 기울기 버퍼, 캐시된 입력(Cached Input), 중간 출력(Intermediate Output)의 크기에 영향을 받는다. D개의 입력 특성과 M개의 출력 특성을 가진 계층은 D × M개의 학습 가능한 가중치(Trainable Weight)를 포함하며, 편향이 활성화된 경우 M개의 편향 매개변수를 추가로 포함한다. 모멘텀(Momentum)이나 적응형 기울기 통계량(Adaptive Gradient Statistics)과 같은 추가 상태를 유지하는 최적화기는 이러한 매개변수와 관련된 전체 메모리 요구사항(Memory Requirement)을 증가시킨다.

선형 계층은 비선형 활성화 함수(Nonlinear Activation Function)와 결합될 때 표현력(Expressiveness)이 크게 향상된다. 중간에 비선형 연산(Nonlinear Operation)이 포함되지 않은 일련의 아핀 변환은 신경망의 깊이(Network Depth)와 관계없이 하나의 아핀 변환과 동일하다. ReLU, 시그모이드, 하이퍼볼릭 탄젠트와 같은 활성화 함수를 도입하면 여러 선형 계층이 복잡한 비선형 매핑(Nonlinear Mapping)을 구성하고 데이터로부터 계층적 표현(Hierarchical Representation)을 학습할 수 있다.

순차 컨테이너(Sequential Container) 내에서 선형 계층은 일관된 연산 인터페이스(Computational Interface)를 통해 활성화 계층(Activation Layer), 드롭아웃 계층(Dropout Layer), 정규화 계층(Normalization Layer)과 결합될 수 있다. 한 계층의 출력 차원은 다음 구성 요소가 요구하는 입력 차원과 일치해야 한다. 역전파 과정에서 각 계층은 후속 계층(Successor Layer)으로부터 기울기를 수신하고 이전 계층으로 기울기를 반환함으로써 전체 아키텍처에 걸쳐 체계적인 종단 간 학습(End-to-End Learning)을 가능하게 한다.

선형 계층의 테스트(Testing)는 작고 결정론적인 수치 예제(Deterministic Numerical Example)에서 시작해야 한다. 수동으로 선택한 입력, 가중치, 편향을 사용하면 예상 출력(Expected Output)을 독립적으로 계산하고 구현된 순전파 메서드의 결과와 비교할 수 있다. 역전파 정확성(Backward Correctness)은 수치적 기울기 검사(Numerical Gradient Checking)를 통해 검증해야 한다. 이 방법은 매개변수에 작은 섭동(Parameter Perturbation)을 적용하여 미분을 근사하고, 이를 계층에서 계산한 해석적 기울기(Analytical Gradient)와 비교한다.

추가적인 테스트는 서로 다른 배치 크기, 입력 차원, 출력 차원, 초기화 전략, 편향의 사용 여부에 따른 구성을 포함해야 한다. 반복적인 순전파 및 역전파 실행을 통해 매개변수가 영속적으로 유지되는지, 캐시 정보가 올바르게 관리되는지, 기울기 누적이 의도된 정책(Intended Policy)을 따르는지를 검증해야 한다. 확립된 딥러닝 프레임워크(Established Deep Learning Framework)와의 비교는 수치적 정확성(Numerical Correctness)과 인터페이스 호환성(Interface Compatibility)에 대한 추가적인 신뢰성을 제공할 수 있다.

선형 계층은 궁극적으로 더욱 발전된 연산 모듈(Computational Module)을 위한 참조 구현(Reference Implementation)의 역할을 수행한다. 비교적 단순한 수학적 구조(Mathematical Structure)는 텐서 변환(Tensor Transformation), 학습 가능한 매개변수, 기울기 계산, 외부 최적화(External Optimization) 사이의 본질적인 관계를 명확하게 드러낸다. 이러한 책임을 신중하게 구현하고 검증함으로써 개발자는 다층 퍼셉트론(Multilayer Perceptron, MLP), 분류 신경망(Classification Network), 회귀 모델(Regression Model), 그리고 점차 정교해지는 신경망 아키텍처를 처음부터 구축하기 위한 신뢰성 높은 기반을 확립할 수 있다.

## 02.02 Bias and Parameter Handling [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Bias and parameter handling constitute essential aspects of neural network implementation because they determine how trainable variables are created, stored, accessed, differentiated, and updated. When building neural networks from scratch, these responsibilities must be explicitly implemented rather than delegated to an existing framework. A consistent parameter management mechanism provides the foundation for reliable training and modular architecture design.

A neural network parameter is a persistent numerical variable whose value can be adjusted during training to minimize an objective function. The most common parameters are weights and biases, although normalization layers and other specialized components may introduce additional trainable variables. Parameters must be distinguished from temporary activations and intermediate computational results because their values persist across successive training iterations.

The bias parameter represents an adjustable offset that allows a neuron or computational layer to shift its output independently of its input values. In a linear layer, the transformation is expressed as Y = XW + b, where W represents the weight matrix and b represents the bias vector. Without the bias term, the transformation is constrained to pass through the origin, which can unnecessarily restrict the representational capacity of the model.

Bias parameters are particularly important when linear transformations are combined with nonlinear activation functions. By shifting the input to an activation function, a bias changes the region in which the neuron operates. For example, a bias can adjust the activation threshold of a ReLU neuron or shift the transition region of a sigmoid function. These adjustments allow neurons to learn more flexible decision boundaries and feature representations.

The dimensional structure of a bias parameter depends on the output configuration of its associated layer. A linear layer with M output features generally contains a bias vector of shape (M,). Each element corresponds to one output feature and is shared across all samples in a batch. This sharing ensures that the same learned transformation is applied consistently to every input sample, regardless of the batch size used during computation.

Broadcasting provides an efficient mechanism for incorporating bias into batched computations. When a matrix multiplication produces an output tensor of shape (N, M), a bias vector of shape (M,) can be added directly to every row. NumPy performs this operation without requiring an explicitly replicated bias matrix. Correct broadcasting behavior simplifies implementation while reducing unnecessary memory allocation and computational overhead.

Bias initialization generally follows different principles from weight initialization. While weights are commonly initialized using random distributions to break symmetry between neurons, biases are frequently initialized to zero. Randomly initialized weights already allow neurons to develop different responses, so random bias initialization is usually unnecessary. Nevertheless, specialized architectures may benefit from nonzero bias initialization under carefully defined conditions.

A layer interface should allow bias usage to be configured explicitly during construction. When bias is enabled, the layer creates and registers the corresponding parameter. When bias is disabled, no bias array or gradient buffer should be allocated. This flexibility is useful in architectures where an affine transformation is immediately followed by batch normalization, which can make the preceding bias redundant during training.

Parameter handling should be implemented through a dedicated abstraction rather than treating every trainable variable as an unrelated numerical array. A parameter container typically stores the current numerical value, its accumulated gradient, and optional metadata describing its trainability. This abstraction establishes a standardized relationship between model variables and optimization algorithms while reducing duplicated management logic across layers.

The numerical value stored within a parameter container represents the current learned state of the model. Its gradient buffer represents the derivative of the objective function with respect to that value. These two components must have compatible shapes and numerical types. Maintaining their association within a single abstraction simplifies gradient accumulation, parameter inspection, optimization, and the serialization of learned model state.

Parameter registration enables the framework to identify trainable variables automatically. When a linear layer creates its weight matrix and optional bias vector, both should be registered through the base module interface. Registration allows external components to retrieve parameters without knowing the internal mathematical structure of the layer. This mechanism becomes increasingly important as neural networks contain larger numbers of heterogeneous and nested computational modules.

Recursive parameter discovery extends registration to composite modules and sequential containers. A model may contain several layers, each of which owns its own trainable variables. The parent module should expose a unified collection of parameters by traversing its registered child modules. This design allows optimizers to operate on an entire neural network through a common interface without manually collecting weights and biases from every individual layer.

Parameter identity must be preserved throughout the training lifecycle. If multiple layers intentionally share the same parameter object, the framework should recognize that object as a single trainable variable. Duplicate registration can cause an optimizer to update the same parameter multiple times during one iteration. Reliable parameter discovery should therefore distinguish shared parameter references from independent parameters that merely contain identical numerical values.

During backward propagation, the gradient of a bias parameter is derived from the upstream gradient associated with the layer output. Because each bias element contributes equally to every sample for its corresponding output feature, its gradient is obtained by summing the upstream gradient across the batch dimension. For an upstream gradient G of shape (N, M), the resulting bias gradient has the shape (M,).

The reduction policy used by the loss function must be respected when calculating parameter gradients. If the upstream gradient already includes normalization by the batch size, the bias gradient should be computed through summation without additional averaging. Applying the same scaling factor repeatedly introduces incorrect gradient magnitudes. Consistent reduction semantics are necessary to maintain mathematical correctness across different batch sizes.

Gradient accumulation is required when a parameter receives contributions from multiple computational paths or successive backward executions. Rather than replacing existing gradient values unconditionally, the parameter container should support additive accumulation. This behavior enables shared parameter training and intentional accumulation across multiple mini-batches. The training infrastructure must define when accumulated gradients are complete and ready for optimization.

Gradient resetting is equally important because gradients from previous optimization cycles should not unintentionally influence subsequent updates. A standardized zero-gradient operation should clear the gradient buffers of all relevant parameters before a new accumulation cycle begins. The framework may reset existing buffers to zero or mark gradients as absent, provided that subsequent backward computation handles the selected representation consistently.

The separation between parameter ownership and parameter optimization is a central design principle. Layers own their parameters and calculate the corresponding gradients, while optimizers determine how those parameters are updated. A stochastic gradient descent optimizer subtracts a learning-rate-scaled gradient from each parameter value, whereas adaptive optimizers maintain additional statistics. Neither approach should require changes to the internal layer implementation.

Different parameter categories may require different optimization policies. Weight matrices and bias vectors can use separate learning rates, regularization strengths, or weight decay settings through parameter groups. Bias parameters and normalization parameters are frequently excluded from weight decay, although this is an architectural and experimental choice rather than a universal requirement. A flexible framework should make these policies configurable and explicit.

Parameter freezing provides a mechanism for excluding selected variables from optimization while preserving their role in forward computation. A frozen parameter retains its numerical value and can still influence gradients propagated to earlier layers. Depending on the implementation, the framework may omit gradient storage for frozen parameters. This capability supports controlled experiments, partial model training, and later extensions involving transfer learning.

Persistent parameter state must be distinguished from persistent non-trainable state. Batch normalization, for example, maintains running statistics that are required during evaluation but are not updated through ordinary gradient-based optimization. Both categories may need to be saved when serializing a model, yet only trainable parameters should be exposed to optimizers. Explicit state classification prevents accidental updates and incomplete model restoration.

Serialization should preserve parameter names, numerical values, shapes, and relevant persistent state in a structured representation. Stable naming conventions allow parameters to be associated with their original layers when loading a saved model. The loading procedure should validate shape compatibility and report missing or unexpected entries. These safeguards reduce the risk of silently restoring incorrect values into an incompatible network architecture.

Parameter handling must also account for numerical precision and memory efficiency. A minimal NumPy-based framework may initially use a consistent floating-point type for parameter values and gradients. Higher precision can be useful during numerical gradient checking, while lower precision may reduce memory consumption in advanced implementations. Uncontrolled type conversions should be avoided because they can introduce numerical inconsistencies and unnecessary allocations.

Testing bias and parameter handling should cover initialization, registration, broadcasting, gradient computation, accumulation, resetting, freezing, and optimizer integration. Small deterministic examples can verify that bias addition produces expected outputs and that bias gradients agree with numerical approximations. Additional tests should confirm that disabled biases are absent from parameter collections and that shared parameters are not updated more than once per optimization step.

Reliable bias and parameter handling ultimately establishes the connection between mathematical layer definitions and the broader learning infrastructure. By providing explicit ownership, standardized registration, correct gradient management, configurable optimization policies, and persistent state management, a from-scratch framework can support increasingly complex neural network architectures while maintaining numerical correctness, modularity, extensibility, and reproducibility throughout the training lifecycle.

편향 및 매개변수 처리(Bias and Parameter Handling)는 학습 가능한 변수가 생성되고, 저장되고, 접근되고, 미분되며, 갱신되는 방식을 결정하기 때문에 신경망 구현(Neural Network Implementation)의 필수적인 측면을 구성한다. 신경망을 처음부터 구현할 때(From Scratch), 이러한 책임은 기존 프레임워크에 위임하는 대신 명시적으로 구현되어야 한다. 일관된 매개변수 관리 메커니즘(Parameter Management Mechanism)은 신뢰성 높은 학습과 모듈형 아키텍처 설계(Modular Architecture Design)의 기반을 제공한다.

신경망 매개변수(Neural Network Parameter)는 목적 함수(Objective Function)를 최소화하기 위해 학습 과정에서 값을 조정할 수 있는 영속적 수치 변수(Persistent Numerical Variable)이다. 가장 일반적인 매개변수는 가중치(Weight)와 편향(Bias)이지만, 정규화 계층(Normalization Layer)과 기타 특수 구성 요소(Specialized Component)는 추가적인 학습 가능 변수(Trainable Variable)를 도입할 수 있다. 매개변수는 연속적인 학습 반복(Training Iteration)에 걸쳐 값이 유지되므로 임시 활성화 값(Temporary Activation) 및 중간 연산 결과(Intermediate Computational Result)와 구분되어야 한다.

편향 매개변수(Bias Parameter)는 뉴런(Neuron) 또는 연산 계층(Computational Layer)이 입력 값과 독립적으로 출력을 이동시킬 수 있도록 하는 조정 가능한 오프셋(Adjustable Offset)을 나타낸다. 선형 계층(Linear Layer)에서 변환은 Y = XW + b로 표현되며, 여기서 W는 가중치 행렬(Weight Matrix), b는 편향 벡터(Bias Vector)를 나타낸다. 편향 항(Bias Term)이 없으면 변환은 원점(Origin)을 통과하도록 제한되며, 이는 모델의 표현 능력(Representational Capacity)을 불필요하게 제한할 수 있다.

편향 매개변수는 선형 변환(Linear Transformation)이 비선형 활성화 함수(Nonlinear Activation Function)와 결합될 때 특히 중요하다. 편향은 활성화 함수의 입력을 이동시킴으로써 뉴런이 동작하는 영역을 변경한다. 예를 들어, 편향은 ReLU 뉴런의 활성화 임계값(Activation Threshold)을 조정하거나 시그모이드 함수(Sigmoid Function)의 전이 영역(Transition Region)을 이동시킬 수 있다. 이러한 조정을 통해 뉴런은 더욱 유연한 결정 경계(Decision Boundary)와 특성 표현(Feature Representation)을 학습할 수 있다.

편향 매개변수의 차원 구조(Dimensional Structure)는 해당 계층의 출력 구성(Output Configuration)에 따라 결정된다. M개의 출력 특성(Output Feature)을 가진 선형 계층은 일반적으로 (M,) 형태의 편향 벡터를 포함한다. 각 원소(Element)는 하나의 출력 특성에 대응하며 배치(Batch)에 포함된 모든 샘플(Sample)에 걸쳐 공유된다. 이러한 공유(Sharing)는 연산 과정에서 사용되는 배치 크기(Batch Size)와 관계없이 동일하게 학습된 변환이 모든 입력 샘플에 일관되게 적용되도록 보장한다.

브로드캐스팅(Broadcasting)은 배치 단위 연산(Batched Computation)에 편향을 통합하기 위한 효율적인 메커니즘을 제공한다. 행렬 곱셈(Matrix Multiplication)이 (N, M) 형태의 출력 텐서(Output Tensor)를 생성하면, (M,) 형태의 편향 벡터를 모든 행에 직접 더할 수 있다. NumPy는 명시적으로 복제된 편향 행렬(Replicated Bias Matrix)을 생성할 필요 없이 이러한 연산을 수행한다. 올바른 브로드캐스팅 동작은 구현을 단순화하면서 불필요한 메모리 할당(Memory Allocation)과 연산 오버헤드(Computational Overhead)를 감소시킨다.

편향 초기화(Bias Initialization)는 일반적으로 가중치 초기화(Weight Initialization)와 다른 원칙을 따른다. 가중치는 뉴런 사이의 대칭성(Symmetry)을 깨뜨리기 위해 일반적으로 무작위 분포(Random Distribution)를 사용하여 초기화되는 반면, 편향은 흔히 0으로 초기화된다. 무작위로 초기화된 가중치는 이미 뉴런이 서로 다른 반응을 발전시킬 수 있도록 하므로 무작위 편향 초기화(Random Bias Initialization)는 일반적으로 불필요하다. 그럼에도 불구하고 특수한 아키텍처는 신중하게 정의된 조건에서 0이 아닌 편향 초기화(Nonzero Bias Initialization)를 통해 이점을 얻을 수 있다.

계층 인터페이스(Layer Interface)는 생성 과정에서 편향 사용 여부를 명시적으로 설정할 수 있도록 해야 한다. 편향이 활성화되면 계층은 대응하는 매개변수를 생성하고 등록한다. 편향이 비활성화되면 편향 배열(Bias Array)이나 기울기 버퍼(Gradient Buffer)가 할당되어서는 안 된다. 이러한 유연성(Flexibility)은 아핀 변환(Affine Transformation) 직후에 배치 정규화(Batch Normalization)가 적용되는 아키텍처에서 유용하며, 이러한 구성에서는 학습 중 이전 계층의 편향이 중복된 역할을 수행하여 불필요해질 수 있다.

매개변수 처리(Parameter Handling)는 모든 학습 가능 변수를 서로 관련 없는 수치 배열(Numerical Array)로 취급하는 대신 전용 추상화(Dedicated Abstraction)를 통해 구현되어야 한다. 매개변수 컨테이너(Parameter Container)는 일반적으로 현재 수치 값(Numerical Value), 누적된 기울기(Accumulated Gradient), 학습 가능 여부(Trainability)를 설명하는 선택적 메타데이터(Metadata)를 저장한다. 이러한 추상화는 모델 변수(Model Variable)와 최적화 알고리즘(Optimization Algorithm) 사이의 표준화된 관계를 확립하면서 계층 전반에서 중복되는 관리 로직(Management Logic)을 감소시킨다.

매개변수 컨테이너 내부에 저장된 수치 값은 모델의 현재 학습 상태(Learned State)를 나타낸다. 기울기 버퍼는 해당 값에 대한 목적 함수의 미분(Derivative)을 나타낸다. 이러한 두 구성 요소는 서로 호환되는 형태(Shape)와 수치 유형(Numerical Type)을 가져야 한다. 단일 추상화 내에서 이들의 연관성을 유지하면 기울기 누적(Gradient Accumulation), 매개변수 검사(Parameter Inspection), 최적화(Optimization), 학습된 모델 상태의 직렬화(Serialization)를 단순화할 수 있다.

매개변수 등록(Parameter Registration)은 프레임워크가 학습 가능한 변수를 자동으로 식별할 수 있도록 한다. 선형 계층이 가중치 행렬과 선택적 편향 벡터(Optional Bias Vector)를 생성할 때 두 매개변수는 모두 기본 모듈 인터페이스(Base Module Interface)를 통해 등록되어야 한다. 등록을 통해 외부 구성 요소(External Component)는 계층의 내부 수학적 구조를 알지 못하더라도 매개변수를 가져올 수 있다. 이러한 메커니즘은 신경망에 서로 다른 유형의 연산 모듈과 중첩된 연산 모듈(Nested Computational Module)이 더 많이 포함될수록 중요해진다.

재귀적 매개변수 탐색(Recursive Parameter Discovery)은 매개변수 등록을 복합 모듈(Composite Module)과 순차 컨테이너(Sequential Container)로 확장한다. 모델은 여러 계층을 포함할 수 있으며, 각 계층은 자체적인 학습 가능 변수를 소유한다. 상위 모듈(Parent Module)은 등록된 하위 모듈(Child Module)을 순회함으로써 통합된 매개변수 컬렉션(Unified Parameter Collection)을 제공해야 한다. 이러한 설계를 통해 최적화기(Optimizer)는 모든 개별 계층에서 가중치와 편향을 수동으로 수집하지 않고도 공통 인터페이스(Common Interface)를 통해 전체 신경망에 대해 동작할 수 있다.

매개변수 동일성(Parameter Identity)은 전체 학습 생명주기(Training Lifecycle)에 걸쳐 유지되어야 한다. 여러 계층이 의도적으로 동일한 매개변수 객체(Parameter Object)를 공유하는 경우 프레임워크는 해당 객체를 하나의 학습 가능 변수로 인식해야 한다. 중복 등록(Duplicate Registration)은 최적화기가 한 번의 반복 과정에서 동일한 매개변수를 여러 차례 갱신하도록 만들 수 있다. 따라서 신뢰성 높은 매개변수 탐색은 공유된 매개변수 참조(Shared Parameter Reference)와 단순히 동일한 수치 값을 포함하는 독립적인 매개변수(Independent Parameter)를 구분해야 한다.

역전파(Backward Propagation) 과정에서 편향 매개변수의 기울기는 계층 출력과 관련된 상류 기울기(Upstream Gradient)로부터 도출된다. 각 편향 원소는 대응하는 출력 특성에 대해 모든 샘플에 동일하게 기여하므로, 해당 기울기는 배치 차원(Batch Dimension)에 걸쳐 상류 기울기를 합산함으로써 얻어진다. 상류 기울기 G의 형태가 (N, M)인 경우, 결과 편향 기울기(Bias Gradient)의 형태는 (M,)이 된다.

매개변수 기울기(Parameter Gradient)를 계산할 때는 손실 함수(Loss Function)에서 사용하는 축약 정책(Reduction Policy)을 준수해야 한다. 상류 기울기에 이미 배치 크기에 따른 정규화(Normalization)가 포함되어 있다면 편향 기울기는 추가적인 평균화(Averaging) 없이 합산을 통해 계산되어야 한다. 동일한 스케일링 계수(Scaling Factor)를 반복적으로 적용하면 잘못된 기울기 크기(Gradient Magnitude)가 발생한다. 서로 다른 배치 크기에 걸쳐 수학적 정확성(Mathematical Correctness)을 유지하려면 일관된 축약 의미 체계(Reduction Semantics)가 필요하다.

매개변수가 여러 연산 경로(Computational Path) 또는 연속적인 역전파 실행(Backward Execution)으로부터 기여분을 전달받는 경우 기울기 누적이 필요하다. 매개변수 컨테이너는 기존 기울기 값을 무조건 교체하는 대신 가산 누적(Additive Accumulation)을 지원해야 한다. 이러한 동작은 공유 매개변수 학습(Shared Parameter Training)과 여러 미니배치(Mini-batch)에 걸친 의도적인 기울기 누적을 가능하게 한다. 학습 인프라(Training Infrastructure)는 누적된 기울기가 언제 완성되고 최적화에 사용할 준비가 되는지를 정의해야 한다.

기울기 초기화(Gradient Resetting) 역시 중요하다. 이전 최적화 주기(Optimization Cycle)의 기울기가 후속 갱신에 의도하지 않은 영향을 미쳐서는 안 되기 때문이다. 표준화된 기울기 초기화 연산(Zero-gradient Operation)은 새로운 누적 주기(Accumulation Cycle)가 시작되기 전에 모든 관련 매개변수의 기울기 버퍼를 초기화해야 한다. 프레임워크는 기존 버퍼를 0으로 설정하거나 기울기가 존재하지 않는 상태(Absent Gradient)로 표시할 수 있으며, 후속 역전파 연산은 선택된 표현 방식을 일관되게 처리해야 한다.

매개변수 소유권(Parameter Ownership)과 매개변수 최적화(Parameter Optimization)의 분리는 핵심적인 설계 원칙(Design Principle)이다. 계층은 자신의 매개변수를 소유하고 대응하는 기울기를 계산하는 반면, 최적화기는 이러한 매개변수가 갱신되는 방식을 결정한다. 확률적 경사 하강법 최적화기(Stochastic Gradient Descent Optimizer)는 학습률(Learning Rate)이 곱해진 기울기를 각 매개변수 값에서 차감하는 반면, 적응형 최적화기(Adaptive Optimizer)는 추가적인 통계량(Statistics)을 유지한다. 어느 방식도 내부 계층 구현의 변경을 요구해서는 안 된다.

서로 다른 매개변수 범주(Parameter Category)는 서로 다른 최적화 정책(Optimization Policy)을 요구할 수 있다. 가중치 행렬과 편향 벡터는 매개변수 그룹(Parameter Group)을 통해 별도의 학습률, 정규화 강도(Regularization Strength), 가중치 감쇠(Weight Decay) 설정을 사용할 수 있다. 편향 매개변수와 정규화 매개변수(Normalization Parameter)는 흔히 가중치 감쇠에서 제외되지만, 이는 보편적인 요구사항이 아니라 아키텍처 및 실험에 따른 선택이다. 유연한 프레임워크는 이러한 정책을 명시적으로 설정할 수 있도록 해야 한다.

매개변수 동결(Parameter Freezing)은 선택된 변수가 순전파 연산(Forward Computation)에서 수행하는 역할을 유지하면서 최적화 대상에서는 제외할 수 있도록 하는 메커니즘을 제공한다. 동결된 매개변수(Frozen Parameter)는 자신의 수치 값을 유지하며 이전 계층으로 전파되는 기울기에 여전히 영향을 미칠 수 있다. 구현 방식에 따라 프레임워크는 동결된 매개변수의 기울기 저장(Gradient Storage)을 생략할 수 있다. 이러한 기능은 통제된 실험(Controlled Experiment), 부분 모델 학습(Partial Model Training), 전이 학습(Transfer Learning)을 포함하는 향후 확장을 지원한다.

영속적 매개변수 상태(Persistent Parameter State)는 영속적 비학습 상태(Persistent Non-trainable State)와 구분되어야 한다. 예를 들어, 배치 정규화는 평가 과정에서 필요하지만 일반적인 기울기 기반 최적화(Gradient-based Optimization)를 통해 갱신되지 않는 이동 통계량(Running Statistics)을 유지한다. 모델을 직렬화할 때 두 범주의 상태를 모두 저장해야 할 수 있지만, 최적화기에는 학습 가능한 매개변수만 제공되어야 한다. 명시적인 상태 분류(State Classification)는 의도하지 않은 갱신과 불완전한 모델 복원(Model Restoration)을 방지한다.

직렬화(Serialization)는 매개변수 이름(Parameter Name), 수치 값, 형태, 관련 영속적 상태를 구조화된 표현(Structured Representation)으로 보존해야 한다. 안정적인 명명 규약(Naming Convention)은 저장된 모델을 불러올 때 매개변수를 원래 계층과 연결할 수 있도록 한다. 불러오기 절차(Loading Procedure)는 형태 호환성(Shape Compatibility)을 검증하고 누락되거나 예상하지 못한 항목을 보고해야 한다. 이러한 보호 장치(Safeguard)는 호환되지 않는 신경망 아키텍처에 잘못된 값이 오류 보고 없이 복원되는 위험을 감소시킨다.

매개변수 처리는 수치 정밀도(Numerical Precision)와 메모리 효율성(Memory Efficiency)도 고려해야 한다. 최소 NumPy 기반 프레임워크는 초기 단계에서 매개변수 값과 기울기에 일관된 부동소수점 유형(Floating-point Type)을 사용할 수 있다. 높은 정밀도는 수치적 기울기 검사(Numerical Gradient Checking) 과정에서 유용할 수 있으며, 낮은 정밀도는 고급 구현에서 메모리 소비(Memory Consumption)를 감소시킬 수 있다. 제어되지 않은 유형 변환(Type Conversion)은 수치적 불일치(Numerical Inconsistency)와 불필요한 메모리 할당을 유발할 수 있으므로 피해야 한다.

편향 및 매개변수 처리 테스트(Testing)는 초기화(Initialization), 등록(Registration), 브로드캐스팅, 기울기 계산(Gradient Computation), 누적(Accumulation), 초기화(Resetting), 동결(Freezing), 최적화기 통합(Optimizer Integration)을 포함해야 한다. 작고 결정론적인 예제(Deterministic Example)를 통해 편향 덧셈(Bias Addition)이 예상 출력을 생성하는지, 편향 기울기가 수치적 근사(Numerical Approximation)와 일치하는지를 검증할 수 있다. 추가적인 테스트는 비활성화된 편향이 매개변수 컬렉션에 포함되지 않는지, 공유 매개변수가 최적화 단계(Optimization Step)마다 한 번을 초과하여 갱신되지 않는지를 확인해야 한다.

신뢰성 높은 편향 및 매개변수 처리는 궁극적으로 수학적 계층 정의(Mathematical Layer Definition)와 보다 광범위한 학습 인프라 사이의 연결을 확립한다. 명시적인 소유권(Explicit Ownership), 표준화된 등록(Standardized Registration), 정확한 기울기 관리(Gradient Management), 설정 가능한 최적화 정책(Configurable Optimization Policy), 영속적 상태 관리(Persistent State Management)를 제공함으로써 처음부터 구현한 프레임워크(From-scratch Framework)는 전체 학습 생명주기에 걸쳐 수치적 정확성(Numerical Correctness), 모듈성(Modularity), 확장성(Extensibility), 재현성(Reproducibility)을 유지하면서 점차 복잡해지는 신경망 아키텍처를 지원할 수 있다.

## 02.03 Activation Layers ReLU Sigmoid Tanh [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Activation layers are essential components of neural networks because they introduce nonlinear transformations into otherwise linear computational structures. Without nonlinear activation functions, multiple consecutive linear layers remain mathematically equivalent to a single affine transformation. When implementing neural networks from scratch, activation layers provide the mechanisms through which models acquire nonlinear representational capabilities and learn complex relationships within data.

An activation layer receives the output of a preceding computational layer and applies a predefined mathematical function to its elements. Unlike a linear layer, conventional activation layers such as ReLU, sigmoid, and tanh generally contain no trainable parameters. Nevertheless, they must participate in both forward and backward propagation through the standardized layer interface established within the minimal neural network framework.

The forward method of an activation layer transforms input values into activated output values according to the selected activation function. Its backward method receives an upstream gradient and calculates the gradient with respect to the original input. Because ReLU, sigmoid, and tanh operate independently on individual tensor elements, their forward and backward computations can be implemented efficiently using vectorized numerical operations.

The rectified linear unit, commonly known as ReLU, is one of the most widely used activation functions in deep neural networks. Its mathematical definition is f(x) = max(0, x), meaning that positive input values remain unchanged while negative input values are transformed into zero. This simple piecewise transformation introduces nonlinearity while preserving positive signal magnitudes, making it computationally efficient and suitable for many hidden layers.

Implementing the ReLU forward method requires an element-wise maximum operation between the input tensor and zero. NumPy provides vectorized operations that perform this transformation across an entire tensor without explicit iteration over individual elements. The resulting output tensor preserves the original input shape, allowing ReLU to be inserted between linear layers or other computational modules without modifying their dimensional configuration.

The derivative of ReLU is equal to one for positive inputs and zero for negative inputs. At exactly zero, the mathematical derivative is undefined, but practical implementations commonly adopt zero as a computational convention. During backward propagation, the upstream gradient is multiplied element-wise by this derivative. Consequently, positive input positions transmit gradients unchanged, while negative input positions suppress gradient propagation.

To calculate the ReLU derivative efficiently, the activation layer can cache a Boolean mask indicating which input elements were positive during forward propagation. This mask contains the information required for backward computation without necessarily retaining the complete input tensor. Such caching strategies demonstrate how activation layer implementations can reduce temporary memory consumption while preserving gradient correctness.

ReLU is less susceptible to gradient saturation in its positive region than sigmoid and tanh because its derivative remains constant at one. This characteristic can improve gradient propagation through deep networks. However, ReLU does not guarantee the elimination of vanishing or exploding gradients, since the overall gradient behavior also depends on weight matrices, initialization strategies, normalization mechanisms, and network architecture.

A significant limitation of ReLU is the dying ReLU phenomenon, in which a neuron consistently receives negative pre-activation values and consequently produces zero outputs. Because its local gradient also becomes zero, the associated parameters may receive no useful gradient contributions through that neuron. Appropriate initialization, controlled learning rates, and alternative activation functions can reduce the likelihood of persistent inactive neurons.

The sigmoid activation function transforms real-valued inputs into a bounded interval between zero and one. Its mathematical definition is f(x) = 1 / (1 + exp(-x)). Large positive inputs produce outputs approaching one, while large negative inputs produce outputs approaching zero. This bounded and monotonic behavior makes sigmoid particularly useful when a model must represent binary probabilities or continuous gating coefficients.

A straightforward sigmoid implementation evaluates the exponential function directly for every input element. However, extremely negative inputs can cause numerical overflow when calculating exp(-x). A numerically stable implementation should distinguish positive and negative input regions, using 1 / (1 + exp(-x)) for nonnegative values and exp(x) / (1 + exp(x)) for negative values. Both expressions are mathematically equivalent but differ in numerical behavior.

The derivative of sigmoid can be expressed using its activated output rather than the original input. If the sigmoid output is denoted by s, its derivative is calculated as s(1 - s). During backward propagation, the upstream gradient is multiplied element-wise by this expression. Caching the forward output therefore avoids repeated exponential calculations and provides an efficient mechanism for computing analytical gradients.

Sigmoid suffers from gradient saturation when its input values have large positive or negative magnitudes. In these regions, the activated output approaches one or zero, causing its derivative to become very small. The maximum derivative of sigmoid is 0.25, occurring at an input value of zero. Repeated multiplication by small derivatives can contribute to vanishing gradients when sigmoid is used extensively throughout deep hidden layers.

Despite these limitations, sigmoid remains important in specific neural network applications. Binary classification models frequently use sigmoid to convert output logits into probabilities, while multilabel classification models apply sigmoid independently to each output category. Recurrent architectures and other gated computational structures also use sigmoid to regulate information flow through continuous values between zero and one.

The hyperbolic tangent activation function, commonly abbreviated as tanh, maps real-valued inputs into a bounded interval between negative one and positive one. Its mathematical definition can be expressed as f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x)). Unlike sigmoid, tanh is centered around zero, allowing its output representations to contain both positive and negative activation values.

Implementing tanh through its direct exponential expression can introduce numerical overflow for inputs with large magnitudes. NumPy provides a dedicated hyperbolic tangent operation that offers a more reliable and efficient implementation. A from-scratch neural network framework should use such fundamental numerical routines while explicitly implementing the activation layer interface, cache management, and backward gradient computation.

The derivative of tanh can also be calculated directly from its activated output. If the output is represented by t, its derivative is equal to 1 - t². During backward propagation, the layer multiplies the upstream gradient element-wise by this derivative. Caching the activated output eliminates the need to recalculate the hyperbolic tangent function and ensures that the backward operation corresponds to the preceding forward execution.

Tanh provides a maximum derivative of one when its input is zero, which is larger than the maximum derivative of sigmoid. Its zero-centered output can also be beneficial for the optimization behavior of certain network architectures. However, tanh still experiences gradient saturation when its inputs approach extreme positive or negative values, causing the derivative to approach zero and potentially limiting gradient propagation through deep networks.

The three activation functions exhibit different relationships between output range, gradient behavior, and computational cost. ReLU produces nonnegative and unbounded outputs, while sigmoid and tanh produce bounded outputs. ReLU uses a relatively inexpensive comparison operation, whereas sigmoid and tanh involve more complex nonlinear calculations. Their suitability depends on the role of the layer and the mathematical requirements of the surrounding architecture.

Activation function selection should be coordinated with weight initialization. He initialization is commonly associated with ReLU because it accounts for the suppression of negative activations. Xavier initialization is frequently used with sigmoid and tanh to help control signal variance across layers. Appropriate initialization reduces the likelihood of excessive activation magnitudes, premature saturation, and unstable gradient propagation during the early stages of training.

All three activation layers should expose the same external computational interface despite their different mathematical definitions. Each layer accepts an input tensor, returns an output tensor of identical shape, and implements backward propagation using the corresponding local derivative. Because these activation functions contain no trainable parameters, their parameter collections remain empty, allowing optimizers to ignore them without requiring special conditional logic.

Cache management must remain consistent with the execution assumptions of the framework. A simple implementation can store the mask or activated output associated with the most recent forward pass. If the same activation layer instance is reused in multiple computational paths, separate execution contexts may be required to prevent cached information from being overwritten. Correct cache management is essential for reliable gradient computation.

Numerical validation should examine both ordinary and extreme input values. ReLU tests should verify the treatment of positive, negative, and zero inputs, while sigmoid and tanh tests should examine bounded outputs and saturation behavior. Backward tests should compare analytical gradients against numerical gradient approximations. For ReLU, numerical gradient checking should avoid the nondifferentiable point at zero or explicitly account for its chosen derivative convention.

Activation layers can be integrated into sequential containers alongside linear transformations, normalization layers, and dropout mechanisms. During forward propagation, each activation transforms the output of its preceding layer. During backward propagation, it applies its local derivative to the incoming gradient. This modular composition enables multilayer perceptrons and other architectures to be assembled without embedding activation-specific logic directly into trainable linear layers.

Reliable implementation of ReLU, sigmoid, and tanh establishes a practical understanding of how nonlinear transformations influence neural network learning. By explicitly implementing their forward operations, analytical derivatives, numerical stability mechanisms, and temporary state management, developers gain direct insight into gradient propagation and representational capacity. These activation layers provide reusable foundations for increasingly sophisticated neural network architectures built from scratch.

활성화 계층(Activation Layer)은 선형 연산 구조(Linear Computational Structure)에 비선형 변환(Nonlinear Transformation)을 도입하기 때문에 신경망(Neural Network)의 필수적인 구성 요소이다. 비선형 활성화 함수(Nonlinear Activation Function)가 없으면 연속적으로 연결된 여러 선형 계층(Linear Layer)은 수학적으로 하나의 아핀 변환(Affine Transformation)과 동일하다. 신경망을 처음부터 구현할 때(From Scratch), 활성화 계층은 모델이 비선형 표현 능력(Nonlinear Representational Capability)을 확보하고 데이터 내부의 복잡한 관계를 학습할 수 있도록 하는 메커니즘을 제공한다.

활성화 계층은 이전 연산 계층(Preceding Computational Layer)의 출력을 수신하고 각 원소(Element)에 사전에 정의된 수학적 함수(Mathematical Function)를 적용한다. 선형 계층과 달리 ReLU, 시그모이드(Sigmoid), 하이퍼볼릭 탄젠트(Tanh)와 같은 일반적인 활성화 계층은 일반적으로 학습 가능한 매개변수(Trainable Parameter)를 포함하지 않는다. 그럼에도 불구하고 최소 신경망 프레임워크(Minimal Neural Network Framework)에서 확립된 표준화된 계층 인터페이스(Standardized Layer Interface)를 통해 순전파(Forward Propagation)와 역전파(Backward Propagation)에 모두 참여해야 한다.

활성화 계층의 순전파 메서드(Forward Method)는 선택된 활성화 함수에 따라 입력 값을 활성화된 출력 값(Activated Output Value)으로 변환한다. 역전파 메서드(Backward Method)는 상류 기울기(Upstream Gradient)를 수신하고 원래 입력에 대한 기울기를 계산한다. ReLU, 시그모이드, 하이퍼볼릭 탄젠트는 개별 텐서 원소(Tensor Element)에 대해 독립적으로 동작하기 때문에 순전파 및 역전파 연산을 벡터화된 수치 연산(Vectorized Numerical Operation)을 사용하여 효율적으로 구현할 수 있다.

정류 선형 유닛(Rectified Linear Unit)은 일반적으로 ReLU라고 불리며, 심층 신경망(Deep Neural Network)에서 가장 널리 사용되는 활성화 함수 중 하나이다. 수학적 정의는 f(x) = max(0, x)이며, 이는 양수 입력 값은 변경되지 않고 음수 입력 값은 0으로 변환된다는 것을 의미한다. 이러한 단순한 구간별 변환(Piecewise Transformation)은 양수 신호의 크기(Positive Signal Magnitude)를 유지하면서 비선형성(Nonlinearity)을 도입하므로 연산 효율성이 높고 다양한 은닉 계층(Hidden Layer)에 적합하다.

ReLU의 순전파 메서드를 구현하려면 입력 텐서(Input Tensor)와 0 사이의 원소별 최댓값 연산(Element-wise Maximum Operation)이 필요하다. NumPy는 개별 원소를 명시적으로 반복 처리하지 않고 전체 텐서에 걸쳐 이러한 변환을 수행하는 벡터화 연산(Vectorized Operation)을 제공한다. 결과 출력 텐서(Output Tensor)는 원래 입력 형태(Input Shape)를 유지하므로 선형 계층이나 기타 연산 모듈(Computational Module)의 차원 구성(Dimensional Configuration)을 변경하지 않고 그 사이에 ReLU를 삽입할 수 있다.

ReLU의 미분(Derivative)은 양수 입력에 대해 1이고 음수 입력에 대해 0이다. 입력 값이 정확히 0인 지점에서는 수학적으로 미분이 정의되지 않지만, 실제 구현에서는 일반적으로 0을 연산 규약(Computational Convention)으로 채택한다. 역전파 과정에서 상류 기울기는 이러한 미분 값과 원소별로 곱해진다. 결과적으로 양수 입력 위치에서는 기울기가 변경되지 않고 전달되는 반면, 음수 입력 위치에서는 기울기 전파(Gradient Propagation)가 억제된다.

ReLU의 미분을 효율적으로 계산하기 위해 활성화 계층은 순전파 과정에서 어떤 입력 원소가 양수였는지를 나타내는 불리언 마스크(Boolean Mask)를 캐시에 저장할 수 있다. 이러한 마스크는 전체 입력 텐서를 반드시 보존하지 않더라도 역전파 연산(Backward Computation)에 필요한 정보를 포함한다. 이러한 캐싱 전략(Caching Strategy)은 활성화 계층 구현에서 기울기 정확성(Gradient Correctness)을 유지하면서 임시 메모리 소비(Temporary Memory Consumption)를 감소시킬 수 있는 방법을 보여준다.

ReLU는 양수 영역(Positive Region)에서 미분 값이 항상 1로 유지되기 때문에 시그모이드와 하이퍼볼릭 탄젠트보다 기울기 포화(Gradient Saturation)에 덜 민감하다. 이러한 특성은 심층 신경망에서 기울기 전파를 향상시킬 수 있다. 그러나 전체적인 기울기 동작(Gradient Behavior)은 가중치 행렬(Weight Matrix), 초기화 전략(Initialization Strategy), 정규화 메커니즘(Normalization Mechanism), 신경망 아키텍처(Network Architecture)에도 의존하므로 ReLU가 기울기 소실(Vanishing Gradient)이나 기울기 폭발(Exploding Gradient)의 제거를 보장하는 것은 아니다.

ReLU의 중요한 한계는 죽은 ReLU 현상(Dying ReLU Phenomenon)이다. 이는 뉴런(Neuron)이 지속적으로 음수의 활성화 이전 값(Pre-activation Value)을 수신하여 결과적으로 0의 출력을 생성하는 현상을 의미한다. 해당 뉴런의 국소 기울기(Local Gradient) 역시 0이 되므로 관련 매개변수는 해당 뉴런을 통해 유효한 기울기 기여분(Gradient Contribution)을 전달받지 못할 수 있다. 적절한 초기화(Initialization), 제어된 학습률(Controlled Learning Rate), 대체 활성화 함수(Alternative Activation Function)는 지속적으로 비활성화되는 뉴런의 발생 가능성을 감소시킬 수 있다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 실수 입력(Real-valued Input)을 0과 1 사이의 제한된 구간(Bounded Interval)으로 변환한다. 수학적 정의는 f(x) = 1 / (1 + exp(-x))이다. 큰 양수 입력은 1에 가까운 출력을 생성하고, 큰 음수 입력은 0에 가까운 출력을 생성한다. 이러한 유계성(Boundedness)과 단조성(Monotonicity)은 모델이 이진 확률(Binary Probability)이나 연속적인 게이팅 계수(Continuous Gating Coefficient)를 표현해야 하는 경우 시그모이드를 특히 유용하게 만든다.

단순한 시그모이드 구현은 모든 입력 원소에 대해 지수 함수(Exponential Function)를 직접 계산한다. 그러나 극단적으로 작은 음수 입력은 exp(-x)를 계산할 때 수치적 오버플로(Numerical Overflow)를 발생시킬 수 있다. 수치적으로 안정적인 구현(Numerically Stable Implementation)은 양수 및 음수 입력 영역을 구분하여 0 이상의 값에는 1 / (1 + exp(-x))를 사용하고, 음수 값에는 exp(x) / (1 + exp(x))를 사용해야 한다. 두 표현식(Expression)은 수학적으로 동일하지만 수치적 동작(Numerical Behavior)에서는 차이가 존재한다.

시그모이드의 미분은 원래 입력 대신 활성화된 출력(Activated Output)을 사용하여 표현할 수 있다. 시그모이드 출력을 s라고 표현하면 미분 값은 s(1 - s)로 계산된다. 역전파 과정에서는 상류 기울기에 이러한 표현식을 원소별로 곱한다. 따라서 순전파 출력(Forward Output)을 캐시에 저장하면 반복적인 지수 함수 계산(Exponential Computation)을 방지할 수 있으며, 해석적 기울기(Analytical Gradient)를 계산하기 위한 효율적인 메커니즘을 제공할 수 있다.

시그모이드는 입력 값이 큰 양수 또는 음수의 크기를 가질 때 기울기 포화(Gradient Saturation)가 발생한다. 이러한 영역에서는 활성화된 출력이 1 또는 0에 가까워지면서 미분 값이 매우 작아진다. 시그모이드의 최대 미분 값(Maximum Derivative)은 0.25이며, 입력 값이 0일 때 발생한다. 심층 은닉 계층(Deep Hidden Layer) 전반에서 시그모이드가 광범위하게 사용되는 경우 작은 미분 값의 반복적인 곱셈은 기울기 소실(Vanishing Gradient)을 유발하는 요인이 될 수 있다.

이러한 한계에도 불구하고 시그모이드는 특정 신경망 응용 분야(Neural Network Application)에서 여전히 중요하다. 이진 분류 모델(Binary Classification Model)은 출력 로짓(Output Logit)을 확률(Probability)로 변환하기 위해 시그모이드를 자주 사용하며, 다중 레이블 분류 모델(Multilabel Classification Model)은 각 출력 범주(Output Category)에 시그모이드를 독립적으로 적용한다. 순환형 아키텍처(Recurrent Architecture)와 기타 게이트 기반 연산 구조(Gated Computational Structure)에서도 0과 1 사이의 연속적인 값을 통해 정보 흐름(Information Flow)을 조절하기 위해 시그모이드를 사용한다.

하이퍼볼릭 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function)는 일반적으로 tanh로 축약되며, 실수 입력을 -1과 1 사이의 제한된 구간으로 매핑한다. 수학적 정의는 f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))로 표현할 수 있다. 시그모이드와 달리 하이퍼볼릭 탄젠트는 0을 중심으로 하는 특성(Zero-centered Property)을 가지므로 출력 표현(Output Representation)에 양수 및 음수 활성화 값(Activation Value)을 모두 포함할 수 있다.

하이퍼볼릭 탄젠트를 직접적인 지수 표현식(Exponential Expression)을 통해 구현하면 절댓값이 큰 입력에서 수치적 오버플로가 발생할 수 있다. NumPy는 더욱 신뢰성 높고 효율적인 구현을 제공하는 전용 하이퍼볼릭 탄젠트 연산(Dedicated Hyperbolic Tangent Operation)을 제공한다. 처음부터 구현하는 신경망 프레임워크(From-scratch Neural Network Framework)는 이러한 기본 수치 연산 루틴(Fundamental Numerical Routine)을 사용하면서 활성화 계층 인터페이스, 캐시 관리(Cache Management), 역방향 기울기 계산(Backward Gradient Computation)을 명시적으로 구현해야 한다.

하이퍼볼릭 탄젠트의 미분 역시 활성화된 출력으로부터 직접 계산할 수 있다. 출력을 t로 표현하면 미분 값은 1 - t²과 같다. 역전파 과정에서 계층은 상류 기울기에 이러한 미분 값을 원소별로 곱한다. 활성화된 출력을 캐시에 저장하면 하이퍼볼릭 탄젠트 함수를 다시 계산할 필요가 없으며, 역전파 연산이 이전 순전파 실행(Forward Execution)에 정확하게 대응하도록 보장할 수 있다.

하이퍼볼릭 탄젠트는 입력이 0일 때 최대 미분 값인 1을 제공하며, 이는 시그모이드의 최대 미분 값보다 크다. 또한 0 중심 출력(Zero-centered Output)은 특정 신경망 아키텍처의 최적화 동작(Optimization Behavior)에 유리할 수 있다. 그러나 하이퍼볼릭 탄젠트 역시 입력이 극단적으로 큰 양수 또는 음수 값에 가까워질 때 기울기 포화가 발생한다. 이로 인해 미분 값이 0에 가까워지며 심층 신경망에서 기울기 전파가 제한될 수 있다.

세 가지 활성화 함수는 출력 범위(Output Range), 기울기 동작(Gradient Behavior), 연산 비용(Computational Cost) 사이에서 서로 다른 관계를 나타낸다. ReLU는 음수가 아니며 상한이 없는 출력(Nonnegative and Unbounded Output)을 생성하는 반면, 시그모이드와 하이퍼볼릭 탄젠트는 제한된 출력(Bounded Output)을 생성한다. ReLU는 상대적으로 비용이 낮은 비교 연산(Comparison Operation)을 사용하는 반면, 시그모이드와 하이퍼볼릭 탄젠트는 더욱 복잡한 비선형 계산(Nonlinear Computation)을 포함한다. 각 함수의 적합성(Suitability)은 계층의 역할과 주변 아키텍처의 수학적 요구사항(Mathematical Requirement)에 따라 결정된다.

활성화 함수 선택(Activation Function Selection)은 가중치 초기화(Weight Initialization)와 연계되어야 한다. He 초기화(He Initialization)는 음수 활성화 값의 억제(Suppression)를 고려하기 때문에 일반적으로 ReLU와 함께 사용된다. 자비에 초기화(Xavier Initialization)는 계층 전반의 신호 분산(Signal Variance)을 제어하기 위해 시그모이드 및 하이퍼볼릭 탄젠트와 함께 자주 사용된다. 적절한 초기화는 학습 초기 단계에서 과도한 활성화 크기(Activation Magnitude), 조기 포화(Premature Saturation), 불안정한 기울기 전파가 발생할 가능성을 감소시킨다.

세 가지 활성화 계층은 서로 다른 수학적 정의(Mathematical Definition)를 가지지만 동일한 외부 연산 인터페이스(External Computational Interface)를 제공해야 한다. 각 계층은 입력 텐서를 수신하고 동일한 형태의 출력 텐서를 반환하며, 대응하는 국소 미분(Local Derivative)을 사용하여 역전파를 구현한다. 이러한 활성화 함수는 학습 가능한 매개변수를 포함하지 않으므로 매개변수 컬렉션(Parameter Collection)은 빈 상태로 유지된다. 이를 통해 최적화기(Optimizer)는 별도의 조건부 로직(Conditional Logic)을 요구하지 않고 이러한 계층을 최적화 대상에서 제외할 수 있다.

캐시 관리(Cache Management)는 프레임워크의 실행 가정(Execution Assumption)과 일관성을 유지해야 한다. 단순한 구현은 가장 최근의 순전파 과정(Forward Pass)과 관련된 마스크 또는 활성화된 출력을 저장할 수 있다. 동일한 활성화 계층 인스턴스(Activation Layer Instance)가 여러 연산 경로(Computational Path)에서 재사용되는 경우 캐시된 정보(Cached Information)가 덮어쓰이는 것을 방지하기 위해 별도의 실행 문맥(Execution Context)이 필요할 수 있다. 올바른 캐시 관리는 신뢰성 높은 기울기 계산(Gradient Computation)을 위해 필수적이다.

수치적 검증(Numerical Validation)은 일반적인 입력 값과 극단적인 입력 값(Extreme Input Value)을 모두 검사해야 한다. ReLU 테스트는 양수, 음수, 0 입력에 대한 처리 방식을 검증해야 하며, 시그모이드와 하이퍼볼릭 탄젠트 테스트는 제한된 출력 범위와 포화 동작(Saturation Behavior)을 검사해야 한다. 역전파 테스트(Backward Test)는 해석적 기울기를 수치적 기울기 근사(Numerical Gradient Approximation)와 비교해야 한다. ReLU의 경우 수치적 기울기 검사(Numerical Gradient Checking)는 미분 불가능한 지점(Nondifferentiable Point)인 0을 피하거나 선택된 미분 규약(Derivative Convention)을 명시적으로 고려해야 한다.

활성화 계층은 선형 변환, 정규화 계층(Normalization Layer), 드롭아웃 메커니즘(Dropout Mechanism)과 함께 순차 컨테이너(Sequential Container)에 통합될 수 있다. 순전파 과정에서 각 활성화 계층은 이전 계층의 출력을 변환한다. 역전파 과정에서는 수신된 기울기(Incoming Gradient)에 자신의 국소 미분을 적용한다. 이러한 모듈형 조합(Modular Composition)은 활성화 함수에 특화된 로직(Activation-specific Logic)을 학습 가능한 선형 계층 내부에 직접 포함하지 않고도 다층 퍼셉트론(Multilayer Perceptron, MLP)과 기타 신경망 아키텍처를 구성할 수 있도록 한다.

ReLU, 시그모이드, 하이퍼볼릭 탄젠트의 신뢰성 높은 구현은 비선형 변환이 신경망 학습(Neural Network Learning)에 어떠한 영향을 미치는지에 대한 실질적인 이해를 확립한다. 순전파 연산(Forward Operation), 해석적 미분(Analytical Derivative), 수치적 안정성 메커니즘(Numerical Stability Mechanism), 임시 상태 관리(Temporary State Management)를 명시적으로 구현함으로써 개발자는 기울기 전파와 표현 능력(Representational Capacity)에 대한 직접적인 통찰력을 확보할 수 있다. 이러한 활성화 계층은 처음부터 구현하는 점차 정교해지는 신경망 아키텍처를 위한 재사용 가능한 기반(Reusable Foundation)을 제공한다.

## 02.04 Softmax Layer [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

The softmax layer is a fundamental computational component used to transform a collection of real-valued scores into a normalized probability distribution. Unlike element-wise activation functions such as ReLU, sigmoid, and tanh, softmax establishes a mathematical relationship among multiple output elements. This property makes it particularly important in multiclass classification, attention mechanisms, and other neural network architectures that require relative probability assignments.

The input to a softmax layer typically consists of unnormalized scores known as logits. These values may be positive, negative, or zero, and their magnitudes do not directly represent probabilities. Softmax converts these arbitrary numerical scores into nonnegative values whose sum equals one along a specified dimension. Consequently, the resulting output can be interpreted as a categorical probability distribution over a collection of mutually exclusive alternatives.

For an input vector containing M elements, the softmax output corresponding to the i-th element is calculated by dividing exp(xᵢ) by the sum of exp(xⱼ) over all M elements. The exponential transformation ensures that every finite input produces a mathematically positive contribution. The normalization operation then establishes a common denominator, allowing each output value to represent the relative importance of its corresponding input score.

Softmax differs fundamentally from sigmoid in the way it handles relationships between output elements. Sigmoid independently transforms each input value into a number between zero and one, without imposing a constraint on the sum of the outputs. Softmax jointly normalizes all elements along the selected dimension. Increasing one input score therefore increases its corresponding probability while reducing the probabilities assigned to competing alternatives.

In a conventional multiclass classification network, a linear layer generates one logit for each possible class. If the model processes N samples and predicts M classes, the resulting logit tensor has the shape (N, M). Softmax is applied independently to each sample along the class dimension, producing an output tensor with the same shape. Every row represents a separate categorical probability distribution whose elements sum to one.

The selection of the normalization axis is an important implementation detail. A minimal NumPy-based framework may initially restrict softmax to two-dimensional tensors and normalize along the final dimension. A more extensible implementation should support configurable axes and multidimensional tensors. Explicit axis management prevents unintended normalization across independent samples, sequence positions, or unrelated feature groups within the input tensor.

A direct implementation of softmax can produce significant numerical instability because the exponential function grows rapidly for large positive inputs. Even moderately large logits may cause floating-point overflow, resulting in infinite intermediate values. Subsequent division involving these values can produce NaN outputs. Such numerical failures can propagate through the network and invalidate both loss calculations and backward gradient computations.

Numerically stable softmax addresses this problem by subtracting the maximum input value from every element within the normalization group before calculating exponentials. This transformation ensures that the largest adjusted input equals zero and all remaining adjusted inputs are nonpositive. Consequently, the largest exponential value becomes one, preventing exponential overflow for finite inputs without changing the mathematical probability distribution.

The stability of this transformation follows from the shift-invariance property of softmax. Adding or subtracting the same constant from every element within a normalization group does not change its output probabilities. The common exponential factor introduced by the constant cancels between the numerator and denominator. This mathematical property provides a practical foundation for implementing stable softmax without altering its intended behavior.

The forward method should perform maximum reduction, input shifting, exponentiation, summation, and normalization using vectorized numerical operations. NumPy reduction operations should preserve the reduced dimension when necessary to maintain correct broadcasting behavior. Retaining this dimension allows the maximum values and normalization denominators to be applied consistently across the original tensor without unnecessary reshaping or explicit replication.

Softmax should follow the standardized computational interface established for other layers within the from-scratch framework. Its constructor may define the normalization axis, while its forward method calculates the normalized output and stores information required for backward propagation. Because conventional softmax contains no trainable parameters, it should expose an empty parameter collection and remain independent of parameter initialization and optimization procedures.

The backward computation of softmax is more complex than that of element-wise activation functions because each output depends on every input within its normalization group. Changing one input logit affects both its corresponding output probability and the probabilities associated with other logits. Consequently, the derivative cannot be represented solely by independent scalar derivatives applied separately to individual tensor elements.

The complete derivative of softmax is represented by a Jacobian matrix. If the softmax output vector is denoted by s, the derivative of output sᵢ with respect to input xⱼ is expressed as sᵢ(δᵢⱼ - sⱼ), where δᵢⱼ is the Kronecker delta. Diagonal elements therefore have the form sᵢ(1 - sᵢ), while off-diagonal elements have the form -sᵢsⱼ, reflecting the competitive relationship among output probabilities.

Although the Jacobian provides a mathematically complete representation of the derivative, explicitly constructing it is generally inefficient. For M output elements, a single Jacobian contains M × M entries. Processing N independent samples would require storage proportional to N × M². This quadratic memory requirement becomes particularly expensive when softmax operates over large classification spaces or high-dimensional attention distributions.

An efficient backward implementation avoids constructing the complete Jacobian by directly calculating its product with the upstream gradient. If the upstream gradient is represented by G and the cached softmax output by S, the input gradient can be calculated as S multiplied element-wise by G minus the sum of G multiplied element-wise by S along the normalization axis. The reduced sum must retain the appropriate dimension for broadcasting.

This vectorized backward formulation reduces computational and memory complexity from quadratic to linear with respect to the number of elements in each normalization group. It also preserves the original tensor shape and supports batched computation naturally. The formulation illustrates an important principle of neural network implementation: mathematically equivalent derivative expressions can differ substantially in computational efficiency and practical scalability.

The softmax layer only needs to retain its normalized output for the efficient backward computation. Caching the original logits, shifted inputs, and exponential values is generally unnecessary once the forward result has been calculated. This minimal caching strategy reduces temporary memory consumption. However, the cached output must remain associated with the correct forward execution to prevent invalid gradients when a layer instance is reused.

Softmax is frequently combined with categorical cross-entropy loss in multiclass classification. Cross-entropy measures the discrepancy between a predicted probability distribution and a target distribution. For a one-hot encoded target, the loss corresponds to the negative logarithm of the probability assigned to the correct class. Minimizing this objective encourages the model to assign higher probabilities to correct predictions while reducing competing probabilities.

Computing softmax and cross-entropy as separate numerical operations can introduce stability problems when predicted probabilities become extremely small. Floating-point underflow may cause some probabilities to become exactly zero, making their logarithms undefined. Although probability clipping can prevent certain numerical failures, a more reliable approach is to calculate cross-entropy directly from logits using the numerically stable log-sum-exp formulation.

Combining softmax with cross-entropy also simplifies backward propagation considerably. For an individual sample with a normalized target distribution Y and predicted probabilities S, the gradient of cross-entropy with respect to the input logits is S - Y. When the loss is averaged across a batch, this expression must be scaled according to the reduction policy. This simplified gradient avoids unnecessary intermediate derivative calculations.

A from-scratch framework should distinguish between a standalone softmax layer and a fused softmax cross-entropy operation. The standalone layer remains useful when normalized probabilities are required by subsequent computational modules. The fused operation is preferable for classification training when the loss function directly consumes logits. Maintaining this distinction prevents accidental duplicate softmax transformations and inconsistent gradient calculations.

Softmax can also incorporate a temperature parameter that controls the concentration of its output distribution. Dividing logits by a positive temperature before normalization produces sharper distributions at lower temperatures and more uniform distributions at higher temperatures. Temperature scaling is useful in probability calibration, knowledge distillation, and probabilistic sampling. If supported, its backward computation must account for the additional scaling factor.

Numerical validation should verify that softmax outputs remain nonnegative and sum to one within an appropriate floating-point tolerance. Tests should examine identical logits, large positive and negative values, different normalization axes, and varying batch sizes. Identical logits should produce a uniform probability distribution, while adding a common constant to all logits within a normalization group should leave the resulting probabilities unchanged.

Backward validation should compare analytical gradients against numerical gradient approximations using small deterministic input tensors. The sum of the input gradients along each normalization group should be approximately zero because softmax is invariant to uniform shifts in its logits. Tests should also confirm that the optimized backward formulation agrees with explicit Jacobian-based calculations for small examples before it is used in larger network architectures.

A reliable softmax implementation establishes an important connection between numerical transformations, probability distributions, coupled derivatives, and optimization objectives. By explicitly implementing stable forward computation, efficient backward propagation, configurable normalization axes, and appropriate cache management, developers gain practical insight into operations that extend beyond element-wise activation functions. These capabilities provide a reusable foundation for classification networks, attention mechanisms, and advanced neural network architectures built from scratch.

소프트맥스 계층(Softmax Layer)은 실수 값으로 구성된 점수 집합(Real-valued Score Collection)을 정규화된 확률 분포(Normalized Probability Distribution)로 변환하는 데 사용되는 기본적인 연산 구성 요소(Computational Component)이다. ReLU, 시그모이드(Sigmoid), 하이퍼볼릭 탄젠트(Tanh)와 같은 원소별 활성화 함수(Element-wise Activation Function)와 달리 소프트맥스는 여러 출력 원소 사이에 수학적 관계(Mathematical Relationship)를 확립한다. 이러한 특성은 다중 클래스 분류(Multiclass Classification), 어텐션 메커니즘(Attention Mechanism), 상대적 확률 할당(Relative Probability Assignment)이 필요한 기타 신경망 아키텍처에서 특히 중요하다.

소프트맥스 계층의 입력은 일반적으로 로짓(Logit)이라고 불리는 정규화되지 않은 점수(Unnormalized Score)로 구성된다. 이러한 값은 양수, 음수 또는 0일 수 있으며, 그 크기가 직접적으로 확률을 나타내지는 않는다. 소프트맥스는 이러한 임의의 수치 점수(Numerical Score)를 지정된 차원(Dimension)을 따라 합이 1이 되는 음수가 아닌 값(Nonnegative Value)으로 변환한다. 결과적으로 출력은 상호 배타적인 대안(Mutually Exclusive Alternative)의 집합에 대한 범주형 확률 분포(Categorical Probability Distribution)로 해석될 수 있다.

M개의 원소를 포함하는 입력 벡터(Input Vector)에서 i번째 원소에 대응하는 소프트맥스 출력은 exp(xᵢ)를 전체 M개 원소에 대한 exp(xⱼ)의 합으로 나누어 계산한다. 지수 변환(Exponential Transformation)은 모든 유한한 입력(Finite Input)이 수학적으로 양수인 기여분(Positive Contribution)을 생성하도록 보장한다. 이후 정규화 연산(Normalization Operation)은 공통 분모(Common Denominator)를 확립하여 각 출력 값이 대응하는 입력 점수(Input Score)의 상대적 중요도(Relative Importance)를 나타낼 수 있도록 한다.

소프트맥스는 출력 원소 사이의 관계를 처리하는 방식에서 시그모이드와 근본적으로 다르다. 시그모이드는 출력의 합에 대한 제약 조건(Constraint)을 부과하지 않고 각 입력 값을 0과 1 사이의 값으로 독립적으로 변환한다. 반면 소프트맥스는 선택된 차원을 따라 모든 원소를 공동으로 정규화(Joint Normalization)한다. 따라서 하나의 입력 점수가 증가하면 이에 대응하는 확률이 증가하는 동시에 경쟁 대안(Competing Alternative)에 할당된 확률은 감소한다.

일반적인 다중 클래스 분류 신경망(Multiclass Classification Network)에서 선형 계층(Linear Layer)은 가능한 각 클래스(Class)에 대해 하나의 로짓을 생성한다. 모델이 N개의 샘플(Sample)을 처리하고 M개의 클래스를 예측한다면 결과 로짓 텐서(Logit Tensor)의 형태(Shape)는 (N, M)이 된다. 소프트맥스는 클래스 차원(Class Dimension)을 따라 각 샘플에 독립적으로 적용되며, 동일한 형태의 출력 텐서(Output Tensor)를 생성한다. 각 행은 원소의 합이 1인 독립적인 범주형 확률 분포를 나타낸다.

정규화 축(Normalization Axis)의 선택은 중요한 구현 세부사항(Implementation Detail)이다. 최소 NumPy 기반 프레임워크(Minimal NumPy-based Framework)는 초기 단계에서 소프트맥스를 2차원 텐서(Two-dimensional Tensor)로 제한하고 마지막 차원(Final Dimension)을 따라 정규화할 수 있다. 더욱 확장 가능한 구현(Extensible Implementation)은 설정 가능한 축(Configurable Axis)과 다차원 텐서(Multidimensional Tensor)를 지원해야 한다. 명시적인 축 관리(Axis Management)는 입력 텐서 내의 독립적인 샘플, 시퀀스 위치(Sequence Position), 서로 관련 없는 특성 그룹(Feature Group)에 걸쳐 의도하지 않은 정규화가 발생하는 것을 방지한다.

소프트맥스를 직접 구현하면 큰 양수 입력에 대해 지수 함수(Exponential Function)가 급격하게 증가하기 때문에 심각한 수치적 불안정성(Numerical Instability)이 발생할 수 있다. 비교적 큰 로짓만으로도 부동소수점 오버플로(Floating-point Overflow)가 발생하여 무한대의 중간 값(Infinite Intermediate Value)이 생성될 수 있다. 이후 이러한 값을 포함하는 나눗셈 연산(Division Operation)은 NaN(Not a Number) 출력을 생성할 수 있다. 이러한 수치적 오류(Numerical Failure)는 신경망 전체로 전파되어 손실 계산(Loss Computation)과 역방향 기울기 계산(Backward Gradient Computation)을 모두 무효화할 수 있다.

수치적으로 안정적인 소프트맥스(Numerically Stable Softmax)는 지수 값을 계산하기 전에 정규화 그룹(Normalization Group) 내의 모든 원소에서 최댓값(Maximum Value)을 차감함으로써 이러한 문제를 해결한다. 이러한 변환은 조정된 입력 값(Adjusted Input Value) 중 가장 큰 값이 0이 되고 나머지 값은 모두 0 이하가 되도록 보장한다. 결과적으로 가장 큰 지수 값은 1이 되며, 수학적 확률 분포를 변경하지 않으면서 유한한 입력에 대한 지수 오버플로(Exponential Overflow)를 방지할 수 있다.

이러한 변환의 안정성(Stability)은 소프트맥스의 이동 불변성(Shift Invariance) 특성에서 비롯된다. 정규화 그룹 내의 모든 원소에 동일한 상수(Constant)를 더하거나 빼더라도 출력 확률(Output Probability)은 변경되지 않는다. 상수에 의해 도입된 공통 지수 인자(Common Exponential Factor)는 분자(Numerator)와 분모(Denominator) 사이에서 상쇄된다. 이러한 수학적 특성(Mathematical Property)은 소프트맥스의 의도된 동작을 변경하지 않고 안정적인 소프트맥스를 구현하기 위한 실질적인 기반을 제공한다.

순전파 메서드(Forward Method)는 벡터화된 수치 연산(Vectorized Numerical Operation)을 사용하여 최댓값 축약(Maximum Reduction), 입력 이동(Input Shifting), 지수 연산(Exponentiation), 합산(Summation), 정규화(Normalization)를 수행해야 한다. NumPy 축약 연산(Reduction Operation)은 올바른 브로드캐스팅 동작(Broadcasting Behavior)을 유지하기 위해 필요한 경우 축약된 차원(Reduced Dimension)을 보존해야 한다. 이러한 차원을 유지하면 불필요한 형태 변경(Reshaping)이나 명시적인 복제(Explicit Replication) 없이 최댓값과 정규화 분모(Normalization Denominator)를 원래 텐서 전체에 일관되게 적용할 수 있다.

소프트맥스는 처음부터 구현하는 프레임워크(From-scratch Framework) 내에서 다른 계층을 위해 확립된 표준화된 연산 인터페이스(Standardized Computational Interface)를 따라야 한다. 생성자(Constructor)는 정규화 축을 정의할 수 있으며, 순전파 메서드는 정규화된 출력을 계산하고 역전파(Backward Propagation)에 필요한 정보를 저장한다. 일반적인 소프트맥스는 학습 가능한 매개변수(Trainable Parameter)를 포함하지 않으므로 빈 매개변수 컬렉션(Empty Parameter Collection)을 제공하고 매개변수 초기화(Parameter Initialization) 및 최적화 절차(Optimization Procedure)와 독립적으로 유지되어야 한다.

소프트맥스의 역전파 연산(Backward Computation)은 각 출력이 정규화 그룹 내의 모든 입력에 의존하기 때문에 원소별 활성화 함수의 역전파 연산보다 복잡하다. 하나의 입력 로짓(Input Logit)을 변경하면 이에 대응하는 출력 확률뿐만 아니라 다른 로짓과 관련된 확률에도 영향을 미친다. 따라서 미분(Derivative)은 개별 텐서 원소(Tensor Element)에 독립적으로 적용되는 스칼라 미분(Scalar Derivative)만으로 표현될 수 없다.

소프트맥스의 전체 미분(Complete Derivative)은 야코비안 행렬(Jacobian Matrix)로 표현된다. 소프트맥스 출력 벡터(Softmax Output Vector)를 s라고 표현하면, 입력 xⱼ에 대한 출력 sᵢ의 미분은 sᵢ(δᵢⱼ - sⱼ)로 표현되며, 여기서 δᵢⱼ는 크로네커 델타(Kronecker Delta)를 나타낸다. 따라서 대각 원소(Diagonal Element)는 sᵢ(1 - sᵢ)의 형태를 가지며, 비대각 원소(Off-diagonal Element)는 -sᵢsⱼ의 형태를 가진다. 이는 출력 확률 사이의 경쟁 관계(Competitive Relationship)를 반영한다.

야코비안은 미분에 대한 수학적으로 완전한 표현(Mathematically Complete Representation)을 제공하지만, 이를 명시적으로 구성하는 것은 일반적으로 비효율적이다. M개의 출력 원소에 대해 하나의 야코비안은 M × M개의 항목을 포함한다. N개의 독립적인 샘플을 처리하려면 N × M²에 비례하는 저장 공간(Storage Space)이 필요하다. 이러한 이차적 메모리 요구사항(Quadratic Memory Requirement)은 소프트맥스가 대규모 분류 공간(Large Classification Space)이나 고차원 어텐션 분포(High-dimensional Attention Distribution)에 대해 동작할 때 특히 높은 비용을 발생시킨다.

효율적인 역전파 구현(Efficient Backward Implementation)은 전체 야코비안을 구성하는 대신 상류 기울기(Upstream Gradient)와의 곱을 직접 계산한다. 상류 기울기를 G, 캐시된 소프트맥스 출력(Cached Softmax Output)을 S라고 표현하면, 입력 기울기(Input Gradient)는 G에서 G와 S의 원소별 곱(Element-wise Product)을 정규화 축에 따라 합산한 값을 차감한 후 S와 원소별로 곱하여 계산할 수 있다. 축약된 합(Reduced Sum)은 브로드캐스팅을 위해 적절한 차원을 유지해야 한다.

이러한 벡터화된 역전파 공식(Vectorized Backward Formulation)은 각 정규화 그룹에 포함된 원소 수에 대한 연산 복잡도(Computational Complexity)와 메모리 복잡도(Memory Complexity)를 이차적 복잡도(Quadratic Complexity)에서 선형 복잡도(Linear Complexity)로 감소시킨다. 또한 원래 텐서 형태를 유지하고 배치 단위 연산(Batched Computation)을 자연스럽게 지원한다. 이러한 공식은 수학적으로 동일한 미분 표현식(Mathematically Equivalent Derivative Expression)이라도 연산 효율성(Computational Efficiency)과 실질적인 확장성(Practical Scalability)에서 상당한 차이가 발생할 수 있다는 신경망 구현의 중요한 원칙을 보여준다.

소프트맥스 계층은 효율적인 역전파 연산을 위해 정규화된 출력(Normalized Output)만 보존하면 된다. 순전파 결과(Forward Result)가 계산된 이후에는 원래 로짓(Original Logit), 이동된 입력(Shifted Input), 지수 값(Exponential Value)을 캐시에 저장할 필요가 일반적으로 없다. 이러한 최소 캐싱 전략(Minimal Caching Strategy)은 임시 메모리 소비(Temporary Memory Consumption)를 감소시킨다. 그러나 계층 인스턴스(Layer Instance)가 재사용될 때 잘못된 기울기가 발생하지 않도록 캐시된 출력은 올바른 순전파 실행(Forward Execution)과 연결되어 있어야 한다.

소프트맥스는 다중 클래스 분류에서 범주형 교차 엔트로피 손실(Categorical Cross-Entropy Loss)과 자주 결합된다. 교차 엔트로피(Cross-Entropy)는 예측 확률 분포(Predicted Probability Distribution)와 목표 분포(Target Distribution) 사이의 불일치(Discrepancy)를 측정한다. 원-핫 인코딩된 목표(One-hot Encoded Target)의 경우 손실은 정답 클래스(Correct Class)에 할당된 확률의 음의 로그(Negative Logarithm)에 해당한다. 이러한 목적 함수(Objective Function)를 최소화하면 모델이 올바른 예측에 더 높은 확률을 할당하면서 경쟁 클래스의 확률을 감소시키도록 유도할 수 있다.

소프트맥스와 교차 엔트로피를 별도의 수치 연산(Numerical Operation)으로 계산하면 예측 확률이 극단적으로 작아질 때 안정성 문제가 발생할 수 있다. 부동소수점 언더플로(Floating-point Underflow)로 인해 일부 확률이 정확히 0이 될 수 있으며, 이 경우 로그 값(Logarithmic Value)은 정의되지 않는다. 확률 클리핑(Probability Clipping)을 통해 특정 수치적 오류를 방지할 수 있지만, 더욱 신뢰성 높은 접근 방식은 수치적으로 안정적인 로그-합-지수 공식(Log-Sum-Exp Formulation)을 사용하여 로짓으로부터 교차 엔트로피를 직접 계산하는 것이다.

소프트맥스와 교차 엔트로피의 결합은 역전파 과정도 상당히 단순화한다. 정규화된 목표 분포(Normalized Target Distribution) Y와 예측 확률(Predicted Probability) S를 가진 개별 샘플의 경우, 입력 로짓에 대한 교차 엔트로피의 기울기는 S - Y이다. 손실이 배치 전체에 걸쳐 평균화되는 경우 이러한 표현식은 축약 정책(Reduction Policy)에 따라 스케일링되어야 한다. 이러한 단순화된 기울기(Simplified Gradient)는 불필요한 중간 미분 계산(Intermediate Derivative Computation)을 방지한다.

처음부터 구현하는 프레임워크는 독립형 소프트맥스 계층(Standalone Softmax Layer)과 융합형 소프트맥스 교차 엔트로피 연산(Fused Softmax Cross-Entropy Operation)을 구분해야 한다. 독립형 계층은 후속 연산 모듈(Subsequent Computational Module)이 정규화된 확률을 필요로 할 때 유용하다. 융합 연산(Fused Operation)은 손실 함수(Loss Function)가 로짓을 직접 입력받는 분류 학습(Classification Training)에 더욱 적합하다. 이러한 구분을 유지하면 의도하지 않은 중복 소프트맥스 변환(Duplicate Softmax Transformation)과 일관되지 않은 기울기 계산(Inconsistent Gradient Computation)을 방지할 수 있다.

소프트맥스는 출력 분포(Output Distribution)의 집중도(Concentration)를 제어하는 온도 매개변수(Temperature Parameter)를 포함할 수도 있다. 정규화 이전에 로짓을 양수의 온도 값(Positive Temperature)으로 나누면 낮은 온도에서는 더욱 뚜렷하게 집중된 분포(Sharper Distribution)가 생성되고, 높은 온도에서는 더욱 균일한 분포(More Uniform Distribution)가 생성된다. 온도 스케일링(Temperature Scaling)은 확률 보정(Probability Calibration), 지식 증류(Knowledge Distillation), 확률적 샘플링(Probabilistic Sampling)에 유용하다. 이러한 기능을 지원하는 경우 역전파 연산은 추가적인 스케일링 계수(Scaling Factor)를 고려해야 한다.

수치적 검증(Numerical Validation)은 소프트맥스 출력이 음수가 아닌 상태를 유지하며 적절한 부동소수점 허용 오차(Floating-point Tolerance) 범위 내에서 합이 1이 되는지를 확인해야 한다. 테스트는 동일한 로짓(Identical Logit), 큰 양수 및 음수 값, 서로 다른 정규화 축, 다양한 배치 크기(Batch Size)를 검사해야 한다. 동일한 로짓은 균일한 확률 분포(Uniform Probability Distribution)를 생성해야 하며, 정규화 그룹 내의 모든 로짓에 공통 상수를 더하더라도 결과 확률은 변경되지 않아야 한다.

역전파 검증(Backward Validation)은 작고 결정론적인 입력 텐서(Deterministic Input Tensor)를 사용하여 해석적 기울기(Analytical Gradient)를 수치적 기울기 근사(Numerical Gradient Approximation)와 비교해야 한다. 소프트맥스는 로짓의 균일한 이동(Uniform Shift)에 대해 불변성을 가지므로 각 정규화 그룹을 따라 계산된 입력 기울기의 합은 근사적으로 0이 되어야 한다. 또한 최적화된 역전파 공식(Optimized Backward Formulation)을 더 큰 신경망 아키텍처에 사용하기 전에 작은 예제에서 명시적인 야코비안 기반 계산(Jacobian-based Computation)과 일치하는지를 확인해야 한다.

신뢰성 높은 소프트맥스 구현은 수치적 변환(Numerical Transformation), 확률 분포(Probability Distribution), 상호 결합된 미분(Coupled Derivative), 최적화 목적 함수(Optimization Objective) 사이의 중요한 연결 관계를 확립한다. 안정적인 순전파 연산(Stable Forward Computation), 효율적인 역전파(Efficient Backward Propagation), 설정 가능한 정규화 축(Configurable Normalization Axis), 적절한 캐시 관리(Cache Management)를 명시적으로 구현함으로써 개발자는 원소별 활성화 함수의 범위를 넘어서는 연산에 대한 실질적인 통찰력을 확보할 수 있다. 이러한 기능은 처음부터 구현하는 분류 신경망(Classification Network), 어텐션 메커니즘, 고급 신경망 아키텍처(Advanced Neural Network Architecture)를 위한 재사용 가능한 기반(Reusable Foundation)을 제공한다.

## 02.05 Dropout Layer [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Dropout is a regularization technique that reduces the tendency of neural networks to overfit training data by randomly deactivating a subset of their activations during training. Unlike linear layers, dropout does not introduce trainable weights or biases. Instead, it modifies the computational behavior of the network through stochastic masking, encouraging the development of more distributed and robust feature representations.

The fundamental motivation behind dropout is to prevent excessive dependence on particular neurons or combinations of features. During conventional training, neurons may develop strong dependencies on one another, a phenomenon commonly referred to as co-adaptation. Randomly removing selected activations during training disrupts these dependencies and encourages the remaining computational units to learn representations that remain useful under varying conditions.

A dropout layer is typically configured using a dropout probability p, which determines the probability that an individual activation will be set to zero during training. The complementary probability q = 1 - p represents the probability that an activation will be retained. For example, a dropout probability of 0.2 means that each activation has an independent probability of 20 percent of being removed during a standard element-wise dropout operation.

The random selection of activations is performed using a Bernoulli distribution. For an input tensor X, the dropout layer generates a binary mask M with the same shape as the input. Each mask element is independently assigned a value of one with probability q and zero with probability p. Multiplying the input tensor element-wise by this mask suppresses selected activations while preserving the remaining values before scaling.

A straightforward masking operation reduces the expected magnitude of the output activations because only a fraction of the original values remains active. Without compensation, the statistical properties of the network during training would differ from those observed during inference. This discrepancy could negatively affect prediction behavior when dropout is disabled, particularly in architectures containing multiple dropout layers.

Modern neural network frameworks commonly address this issue through inverted dropout. Under this formulation, the retained activations are divided by the retention probability q during training. The forward operation is expressed as Y = X ⊙ M / q, where ⊙ represents element-wise multiplication. This scaling ensures that the expected output of the dropout layer equals its original input when averaged over possible random masks.

The expectation-preserving property of inverted dropout simplifies the transition between training and inference. Because the required scaling is already applied during training, the dropout layer can behave as an identity transformation during evaluation. No additional multiplication or normalization is necessary at inference time. This design reduces computational overhead and maintains a consistent expected activation magnitude across execution modes.

A dropout layer should follow the standardized layer interface established within the minimal neural network framework. Its constructor defines the dropout probability and may accept a random number generator or seed configuration. The forward method applies stochastic masking when training is enabled, while the backward method propagates gradients according to the mask generated during the corresponding forward execution.

The distinction between training mode and evaluation mode is particularly important for dropout. During training, the layer generates random masks and modifies the incoming activations. During evaluation, the layer returns its input without stochastic modification. If this distinction is implemented incorrectly, predictions may become unnecessarily random, validation results may fluctuate, and deployed models may exhibit inconsistent behavior.

Training and evaluation modes should be controlled through the base module interface rather than through isolated flags managed independently by each layer. When a parent model changes its execution mode, the corresponding state should propagate recursively to all registered child modules. This mechanism ensures that dropout and other mode-dependent layers, such as batch normalization, behave consistently throughout complex neural network architectures.

The forward implementation of dropout should use vectorized numerical operations to generate and apply the random mask. NumPy provides random number generation routines that can produce uniform random values or Bernoulli samples across an entire tensor. Comparing uniformly distributed random values against the dropout probability produces a Boolean mask without requiring explicit iteration over individual samples or activation elements.

The random mask generated during forward propagation must be preserved for backward computation. Generating a new mask during backward propagation would produce gradients that do not correspond to the actual forward transformation. The cached mask therefore represents temporary execution state rather than a persistent model parameter. Its lifecycle must remain consistent with the framework\'s rules for storing and releasing intermediate computational information.

The backward computation of inverted dropout follows directly from its forward definition. If the upstream gradient is represented by G, the gradient with respect to the input is calculated as dX = G ⊙ M / q. Activations removed during forward propagation receive zero gradients through that dropout operation, while retained activations receive gradients scaled by the reciprocal of the retention probability.

During evaluation mode, the dropout layer behaves as an identity transformation in both forward and backward computations, provided that backward execution is supported in that mode. The incoming gradient can therefore be returned without modification. The implementation must ensure that backward behavior corresponds to the mode used during the associated forward pass rather than relying on a potentially changed execution flag.

Dropout contains no trainable parameters because its random masks are sampled rather than optimized through gradient descent. Consequently, the layer should expose an empty parameter collection and should not allocate weight or bias gradient buffers. Its configuration values, such as dropout probability, remain part of the model definition, while randomly generated masks belong exclusively to the temporary computational state.

Random number management is an important consideration when implementing stochastic layers from scratch. A framework may use a centralized random number generator or allow individual layers to maintain dedicated generators. Centralized management simplifies global reproducibility, while dedicated generators provide greater control over independent stochastic operations. Both approaches require clearly defined policies for initialization and random state management.

Reproducibility requires more than assigning a fixed random seed at the beginning of training. The order and number of random operations also influence the generated masks. Reinitializing the random generator before every forward pass can unintentionally produce identical dropout patterns, reducing the intended stochastic diversity. A reliable implementation should allow the random state to advance naturally while supporting deterministic reproduction of controlled experiments.

The dropout probability must be validated carefully during layer construction. A probability of zero represents an identity transformation because every activation is retained. Probabilities between zero and one enable conventional inverted dropout, while a probability of one makes the scaling denominator equal to zero. A minimal implementation should reject unsupported probabilities explicitly or define a separate behavior for complete deactivation.

The selection of dropout probability involves a balance between regularization strength and learning capacity. A small probability introduces limited stochastic disruption, whereas a large probability removes a substantial fraction of the available information during training. Excessive dropout can slow convergence, increase gradient variability, and cause underfitting. The appropriate configuration should therefore be determined through controlled experiments and validation performance.

Dropout is commonly applied after nonlinear activation layers in multilayer perceptrons and other feedforward architectures. It may also be placed before a subsequent linear transformation, where the randomly modified representations become the input features for the next layer. However, dropout placement is an architectural decision rather than a universal rule, and its effectiveness depends on the structure and statistical properties of the surrounding computational modules.

The interaction between dropout and normalization layers requires particular attention. Dropout modifies the distribution and variance of activations during training, even when their expected values are preserved. If batch normalization follows dropout, its running statistics may reflect the masked activation distribution rather than the distribution observed during evaluation. Such interactions should be considered when selecting layer ordering and regularization strategies.

Conventional dropout operates independently on individual tensor elements, but specialized variants use structured masking patterns. Spatial dropout can deactivate entire feature channels, while other variants may remove complete computational branches or groups of related activations. These extensions demonstrate how the fundamental masking principle can be adapted to different tensor structures, although they require additional decisions regarding mask dimensions and broadcasting behavior.

The regularization effect of dropout can also be interpreted as training a collection of related subnetworks that share parameters. Each random mask temporarily changes the active computational structure, allowing the network to encounter different combinations of features during successive training iterations. Evaluation with the complete network provides an efficient approximation to combining these stochastic subnetworks, rather than explicitly evaluating every possible configuration.

Numerical validation should verify that dropout preserves tensor shapes, produces the expected proportion of inactive elements over sufficiently large samples, and maintains approximately the original activation mean across repeated stochastic executions. Backward tests should use a fixed mask when comparing analytical and numerical gradients. Additional tests should confirm deterministic identity behavior during evaluation and correct handling of boundary probability values.

A reliable dropout implementation establishes a practical foundation for incorporating stochastic regularization into neural networks built from scratch. By explicitly managing random masks, expectation-preserving scaling, execution modes, gradient propagation, and reproducibility, developers gain insight into the relationship between regularization and computational behavior. These mechanisms support the construction of modular neural network architectures with improved generalization potential and reliable inference behavior.

드롭아웃(Dropout)은 학습 과정에서 일부 활성화 값을 무작위로 비활성화함으로써 신경망(Neural Network)이 학습 데이터(Training Data)에 과적합(Overfitting)되는 경향을 감소시키는 규제 기법(Regularization Technique)이다. 선형 계층(Linear Layer)과 달리 드롭아웃은 학습 가능한 가중치(Trainable Weight)나 편향(Bias)을 도입하지 않는다. 대신 확률적 마스킹(Stochastic Masking)을 통해 신경망의 연산 동작(Computational Behavior)을 변경하여 더욱 분산되고 강건한 특성 표현(Distributed and Robust Feature Representation)의 형성을 유도한다.

드롭아웃의 근본적인 동기(Fundamental Motivation)는 특정 뉴런(Neuron)이나 특성 조합(Feature Combination)에 대한 과도한 의존성을 방지하는 것이다. 일반적인 학습 과정에서 뉴런은 서로 강한 의존 관계를 형성할 수 있으며, 이러한 현상을 일반적으로 공동 적응(Co-adaptation)이라고 한다. 학습 과정에서 선택된 활성화 값을 무작위로 제거하면 이러한 의존 관계가 방해받으며, 나머지 연산 유닛(Computational Unit)이 다양한 조건에서도 유용성을 유지하는 표현(Representation)을 학습하도록 유도할 수 있다.

드롭아웃 계층(Dropout Layer)은 일반적으로 드롭아웃 확률(Dropout Probability) p를 사용하여 구성되며, 이는 학습 과정에서 개별 활성화 값이 0으로 설정될 확률을 결정한다. 상보 확률(Complementary Probability) q = 1 - p는 활성화 값이 유지될 확률을 나타낸다. 예를 들어, 드롭아웃 확률이 0.2라는 것은 표준적인 원소별 드롭아웃 연산(Element-wise Dropout Operation)에서 각 활성화 값이 독립적으로 제거될 확률이 20%라는 것을 의미한다.

활성화 값의 무작위 선택(Random Selection)은 베르누이 분포(Bernoulli Distribution)를 사용하여 수행된다. 입력 텐서(Input Tensor) X에 대해 드롭아웃 계층은 입력과 동일한 형태(Shape)를 가진 이진 마스크(Binary Mask) M을 생성한다. 각 마스크 원소(Mask Element)는 확률 q에 따라 독립적으로 1의 값을 할당받고, 확률 p에 따라 0의 값을 할당받는다. 입력 텐서에 이러한 마스크를 원소별로 곱하면 스케일링(Scaling) 이전에 선택된 활성화 값은 억제되고 나머지 값은 유지된다.

단순한 마스킹 연산(Masking Operation)은 원래 값의 일부만 활성 상태로 유지되기 때문에 출력 활성화 값의 기대 크기(Expected Magnitude)를 감소시킨다. 이러한 감소에 대한 보상(Compensation)이 없으면 학습 과정에서의 신경망 통계적 특성(Statistical Property)이 추론(Inference) 과정에서 관찰되는 특성과 달라진다. 이러한 불일치(Discrepancy)는 드롭아웃이 비활성화될 때 예측 동작(Prediction Behavior)에 부정적인 영향을 미칠 수 있으며, 특히 여러 드롭아웃 계층을 포함하는 아키텍처에서 더욱 문제가 될 수 있다.

현대적인 신경망 프레임워크(Neural Network Framework)는 일반적으로 역방향 드롭아웃(Inverted Dropout)을 통해 이러한 문제를 해결한다. 이 공식에서는 학습 과정에서 유지된 활성화 값을 유지 확률(Retention Probability) q로 나눈다. 순전파 연산(Forward Operation)은 Y = X ⊙ M / q로 표현되며, 여기서 ⊙는 원소별 곱셈(Element-wise Multiplication)을 나타낸다. 이러한 스케일링은 가능한 모든 무작위 마스크(Random Mask)에 대해 평균을 계산했을 때 드롭아웃 계층 출력의 기댓값(Expected Value)이 원래 입력과 동일하도록 보장한다.

역방향 드롭아웃의 기댓값 보존 특성(Expectation-preserving Property)은 학습(Training)과 추론(Inference) 사이의 전환을 단순화한다. 필요한 스케일링이 학습 과정에서 이미 적용되었기 때문에 드롭아웃 계층은 평가(Evaluation) 과정에서 항등 변환(Identity Transformation)으로 동작할 수 있다. 추론 시점(Inference Time)에는 추가적인 곱셈이나 정규화(Normalization)가 필요하지 않다. 이러한 설계는 연산 오버헤드(Computational Overhead)를 감소시키고 서로 다른 실행 모드(Execution Mode)에서 일관된 활성화 값의 기대 크기를 유지한다.

드롭아웃 계층은 최소 신경망 프레임워크(Minimal Neural Network Framework) 내에서 확립된 표준화된 계층 인터페이스(Standardized Layer Interface)를 따라야 한다. 생성자(Constructor)는 드롭아웃 확률을 정의하며, 난수 생성기(Random Number Generator) 또는 시드 설정(Seed Configuration)을 입력받을 수 있다. 순전파 메서드(Forward Method)는 학습이 활성화된 경우 확률적 마스킹을 적용하고, 역전파 메서드(Backward Method)는 대응하는 순전파 실행(Forward Execution)에서 생성된 마스크에 따라 기울기(Gradient)를 전파한다.

학습 모드(Training Mode)와 평가 모드(Evaluation Mode)의 구분은 드롭아웃에서 특히 중요하다. 학습 과정에서 계층은 무작위 마스크를 생성하고 입력 활성화 값(Incoming Activation)을 변경한다. 평가 과정에서 계층은 확률적 변경(Stochastic Modification) 없이 입력을 그대로 반환한다. 이러한 구분이 잘못 구현되면 예측 결과(Prediction Result)가 불필요하게 무작위성을 가지게 되고, 검증 결과(Validation Result)가 변동하며, 배포된 모델(Deployed Model)이 일관되지 않은 동작을 나타낼 수 있다.

학습 모드와 평가 모드는 각 계층에서 독립적으로 관리하는 개별 플래그(Isolated Flag)가 아니라 기본 모듈 인터페이스(Base Module Interface)를 통해 제어되어야 한다. 상위 모델(Parent Model)이 실행 모드를 변경하면 대응하는 상태(State)는 등록된 모든 하위 모듈(Child Module)로 재귀적으로 전파(Recursive Propagation)되어야 한다. 이러한 메커니즘은 드롭아웃과 배치 정규화(Batch Normalization) 같은 기타 모드 의존적 계층(Mode-dependent Layer)이 복잡한 신경망 아키텍처 전체에서 일관되게 동작하도록 보장한다.

드롭아웃의 순전파 구현(Forward Implementation)은 무작위 마스크를 생성하고 적용하기 위해 벡터화된 수치 연산(Vectorized Numerical Operation)을 사용해야 한다. NumPy는 전체 텐서에 걸쳐 균등 분포 난수(Uniformly Distributed Random Value) 또는 베르누이 샘플(Bernoulli Sample)을 생성할 수 있는 난수 생성 루틴(Random Number Generation Routine)을 제공한다. 균등 분포 난수를 드롭아웃 확률과 비교하면 개별 샘플이나 활성화 원소를 명시적으로 반복 처리하지 않고도 불리언 마스크(Boolean Mask)를 생성할 수 있다.

순전파(Forward Propagation) 과정에서 생성된 무작위 마스크는 역전파 연산(Backward Computation)을 위해 반드시 보존되어야 한다. 역전파 과정에서 새로운 마스크를 생성하면 실제 순전파 변환(Forward Transformation)에 대응하지 않는 기울기가 생성된다. 따라서 캐시된 마스크(Cached Mask)는 영속적 모델 매개변수(Persistent Model Parameter)가 아닌 임시 실행 상태(Temporary Execution State)를 나타낸다. 이러한 마스크의 생명주기(Lifecycle)는 중간 연산 정보(Intermediate Computational Information)를 저장하고 해제하기 위한 프레임워크의 규칙과 일관성을 유지해야 한다.

역방향 드롭아웃의 역전파 연산은 순전파 정의(Forward Definition)로부터 직접 도출된다. 상류 기울기(Upstream Gradient)를 G라고 표현하면 입력에 대한 기울기(Gradient with Respect to Input)는 dX = G ⊙ M / q로 계산된다. 순전파 과정에서 제거된 활성화 값은 해당 드롭아웃 연산을 통해 0의 기울기를 전달받는 반면, 유지된 활성화 값은 유지 확률의 역수(Reciprocal of Retention Probability)에 의해 스케일링된 기울기를 전달받는다.

평가 모드에서 역전파 실행(Backward Execution)이 지원되는 경우 드롭아웃 계층은 순전파 및 역전파 연산 모두에서 항등 변환으로 동작한다. 따라서 수신된 기울기(Incoming Gradient)는 변경 없이 그대로 반환될 수 있다. 구현 과정에서는 역전파 동작(Backward Behavior)이 이후에 변경되었을 가능성이 있는 실행 플래그(Execution Flag)에 의존하는 대신, 관련 순전파 과정(Forward Pass)에서 사용된 실행 모드에 정확하게 대응하도록 보장해야 한다.

드롭아웃의 무작위 마스크는 경사 하강법(Gradient Descent)을 통해 최적화되는 것이 아니라 샘플링(Sampling)을 통해 생성되므로 드롭아웃은 학습 가능한 매개변수(Trainable Parameter)를 포함하지 않는다. 따라서 계층은 빈 매개변수 컬렉션(Empty Parameter Collection)을 제공해야 하며, 가중치 또는 편향 기울기 버퍼(Gradient Buffer)를 할당해서는 안 된다. 드롭아웃 확률과 같은 설정 값(Configuration Value)은 모델 정의(Model Definition)의 일부로 유지되는 반면, 무작위로 생성된 마스크는 전적으로 임시 연산 상태(Temporary Computational State)에 속한다.

난수 관리(Random Number Management)는 확률적 계층(Stochastic Layer)을 처음부터 구현할 때(From Scratch) 중요한 고려사항이다. 프레임워크는 중앙집중형 난수 생성기(Centralized Random Number Generator)를 사용하거나 개별 계층이 전용 난수 생성기(Dedicated Random Number Generator)를 유지하도록 허용할 수 있다. 중앙집중형 관리는 전역 재현성(Global Reproducibility)을 단순화하는 반면, 전용 생성기는 독립적인 확률적 연산(Independent Stochastic Operation)에 대한 더욱 높은 제어 능력을 제공한다. 두 접근 방식 모두 초기화(Initialization)와 난수 상태 관리(Random State Management)에 대한 명확한 정책을 요구한다.

재현성(Reproducibility)을 확보하려면 학습 시작 시 고정된 난수 시드(Fixed Random Seed)를 할당하는 것 이상의 관리가 필요하다. 난수 연산(Random Operation)의 순서와 횟수 역시 생성되는 마스크에 영향을 미친다. 모든 순전파 과정 이전에 난수 생성기를 다시 초기화하면 의도하지 않게 동일한 드롭아웃 패턴(Dropout Pattern)이 생성되어 의도된 확률적 다양성(Stochastic Diversity)이 감소할 수 있다. 신뢰성 높은 구현은 통제된 실험(Controlled Experiment)의 결정론적 재현(Deterministic Reproduction)을 지원하면서 난수 상태가 자연스럽게 진행되도록 해야 한다.

드롭아웃 확률은 계층 생성(Layer Construction) 과정에서 신중하게 검증되어야 한다. 확률이 0이면 모든 활성화 값이 유지되므로 항등 변환을 나타낸다. 0과 1 사이의 확률은 일반적인 역방향 드롭아웃을 활성화하는 반면, 확률이 1이면 스케일링 분모(Scaling Denominator)가 0이 된다. 최소 구현(Minimal Implementation)은 지원하지 않는 확률을 명시적으로 거부하거나 완전한 비활성화(Complete Deactivation)에 대한 별도의 동작을 정의해야 한다.

드롭아웃 확률의 선택은 규제 강도(Regularization Strength)와 학습 능력(Learning Capacity) 사이의 균형을 포함한다. 작은 확률은 제한적인 확률적 교란(Stochastic Disruption)을 도입하는 반면, 큰 확률은 학습 과정에서 사용 가능한 정보의 상당 부분을 제거한다. 과도한 드롭아웃(Excessive Dropout)은 수렴(Convergence)을 지연시키고 기울기 변동성(Gradient Variability)을 증가시키며 과소적합(Underfitting)을 유발할 수 있다. 따라서 적절한 설정은 통제된 실험과 검증 성능(Validation Performance)을 통해 결정되어야 한다.

드롭아웃은 일반적으로 다층 퍼셉트론(Multilayer Perceptron, MLP)과 기타 순방향 신경망 아키텍처(Feedforward Network Architecture)에서 비선형 활성화 계층(Nonlinear Activation Layer) 이후에 적용된다. 또한 후속 선형 변환(Subsequent Linear Transformation) 이전에 배치될 수 있으며, 이 경우 무작위로 변경된 표현(Randomly Modified Representation)이 다음 계층의 입력 특성(Input Feature)이 된다. 그러나 드롭아웃 배치(Dropout Placement)는 보편적인 규칙이 아니라 아키텍처 설계상의 결정(Architectural Decision)이며, 그 효과는 주변 연산 모듈(Computational Module)의 구조와 통계적 특성에 따라 달라진다.

드롭아웃과 정규화 계층(Normalization Layer) 사이의 상호작용(Interaction)은 특별한 주의를 요구한다. 드롭아웃은 활성화 값의 기댓값이 보존되는 경우에도 학습 과정에서 활성화 분포(Activation Distribution)와 분산(Variance)을 변경한다. 배치 정규화가 드롭아웃 이후에 적용되면 이동 통계량(Running Statistics)은 평가 과정에서 관찰되는 분포가 아니라 마스킹된 활성화 분포(Masked Activation Distribution)를 반영할 수 있다. 계층 순서(Layer Ordering)와 규제 전략(Regularization Strategy)을 선택할 때 이러한 상호작용을 고려해야 한다.

일반적인 드롭아웃(Conventional Dropout)은 개별 텐서 원소(Tensor Element)에 대해 독립적으로 동작하지만, 특수한 변형 기법(Specialized Variant)은 구조화된 마스킹 패턴(Structured Masking Pattern)을 사용한다. 공간적 드롭아웃(Spatial Dropout)은 전체 특성 채널(Feature Channel)을 비활성화할 수 있으며, 기타 변형 기법은 전체 연산 분기(Computational Branch) 또는 서로 관련된 활성화 값의 그룹을 제거할 수 있다. 이러한 확장 기법(Extension)은 기본적인 마스킹 원리(Masking Principle)가 서로 다른 텐서 구조(Tensor Structure)에 어떻게 적용될 수 있는지를 보여주지만, 마스크 차원(Mask Dimension)과 브로드캐스팅 동작(Broadcasting Behavior)에 대한 추가적인 설계 결정이 필요하다.

드롭아웃의 규제 효과(Regularization Effect)는 매개변수를 공유하는 관련 하위 신경망(Subnetwork)의 집합을 학습하는 과정으로도 해석할 수 있다. 각 무작위 마스크는 활성화된 연산 구조(Active Computational Structure)를 일시적으로 변경하여 신경망이 연속적인 학습 반복(Training Iteration) 과정에서 서로 다른 특성 조합을 경험하도록 한다. 전체 신경망(Complete Network)을 사용한 평가는 가능한 모든 구성을 명시적으로 평가하는 대신 이러한 확률적 하위 신경망(Stochastic Subnetwork)을 결합하는 효과에 대한 효율적인 근사(Efficient Approximation)를 제공한다.

수치적 검증(Numerical Validation)은 드롭아웃이 텐서 형태(Tensor Shape)를 유지하는지, 충분히 많은 샘플에 걸쳐 예상된 비활성 원소 비율(Expected Proportion of Inactive Elements)을 생성하는지, 반복적인 확률적 실행(Stochastic Execution)에서 원래 활성화 값의 평균(Activation Mean)을 근사적으로 유지하는지를 확인해야 한다. 역전파 테스트(Backward Test)는 해석적 기울기(Analytical Gradient)와 수치적 기울기(Numerical Gradient)를 비교할 때 고정된 마스크(Fixed Mask)를 사용해야 한다. 추가적인 테스트는 평가 과정에서 결정론적 항등 동작(Deterministic Identity Behavior)이 유지되는지와 경계 확률 값(Boundary Probability Value)이 올바르게 처리되는지를 확인해야 한다.

신뢰성 높은 드롭아웃 구현은 처음부터 구축하는 신경망에 확률적 규제(Stochastic Regularization)를 통합하기 위한 실질적인 기반을 확립한다. 무작위 마스크, 기댓값 보존 스케일링(Expectation-preserving Scaling), 실행 모드, 기울기 전파(Gradient Propagation), 재현성을 명시적으로 관리함으로써 개발자는 규제(Regularization)와 연산 동작 사이의 관계에 대한 통찰력을 확보할 수 있다. 이러한 메커니즘은 향상된 일반화 가능성(Generalization Potential)과 신뢰성 높은 추론 동작(Reliable Inference Behavior)을 갖춘 모듈형 신경망 아키텍처(Modular Neural Network Architecture)의 구축을 지원한다.

## 02.06 BatchNorm Layer [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Batch normalization, commonly abbreviated as BatchNorm, is a normalization technique designed to improve the stability and efficiency of neural network training. It transforms intermediate activations using statistical information calculated from a mini-batch and subsequently applies a learnable affine transformation. When implementing neural networks from scratch, BatchNorm introduces important concepts involving statistical normalization, trainable parameters, persistent state, and execution modes.

The fundamental motivation behind batch normalization is to regulate the numerical distribution of activations as they propagate through successive layers. During training, parameter updates continuously modify the representations produced by earlier computational modules. These changes can influence the optimization behavior of subsequent layers. BatchNorm provides a mechanism for controlling activation magnitudes and improving the conditioning of the learning process.

Although batch normalization was originally motivated by the concept of internal covariate shift, its practical benefits are not exclusively explained by reducing changes in activation distributions. BatchNorm can also improve the smoothness of the optimization landscape and reduce sensitivity to certain parameter configurations. Its effectiveness should therefore be understood in terms of both statistical normalization and broader optimization dynamics.

For a conventional fully connected neural network, the input to a BatchNorm layer can be represented as a tensor X with the shape (N, D), where N denotes the batch size and D denotes the number of features. Normalization is performed independently for each feature across the batch dimension. Consequently, every feature obtains its own statistical mean and variance without combining information from unrelated feature dimensions.

The first step of batch normalization during training is to calculate the mean of each input feature across all samples in the current mini-batch. This operation produces a mean vector with D elements. Subtracting the corresponding mean from each input value centers the feature distribution around zero. Vectorized reduction and broadcasting operations allow this transformation to be implemented efficiently without explicit iteration over individual samples.

The second step calculates the variance of each feature using the squared differences between the original input values and their corresponding batch means. A conventional training-time implementation uses the average squared deviation across the batch. The resulting variance vector describes the dispersion of each feature and provides the statistical information required to regulate the scale of the centered activations.

The centered input is normalized by dividing it by the square root of the corresponding variance plus a small positive constant epsilon. If the batch mean is represented by μ and the batch variance by σ², the normalized input is expressed as X̂ = (X - μ) / sqrt(σ² + ε). The resulting features have approximately zero mean and unit variance, subject to the influence of epsilon and floating-point precision.

The epsilon constant is essential for numerical stability because a feature may exhibit extremely small or even zero variance within a mini-batch. Without epsilon, normalization could involve division by zero or excessively large scaling factors. Epsilon should be configurable but must remain positive. Its value should balance numerical protection against unnecessary distortion of the intended statistical normalization.

Normalization alone can restrict the representational flexibility of a neural network by forcing intermediate features toward standardized distributions. BatchNorm addresses this limitation by introducing two trainable parameters for each normalized feature. The scale parameter gamma controls the magnitude of the normalized activation, while the shift parameter beta introduces an adjustable offset that allows the network to learn an appropriate output distribution.

The final output of the BatchNorm layer is calculated as Y = γ ⊙ X̂ + β, where γ represents the learnable scale vector, β represents the learnable shift vector, and ⊙ denotes element-wise multiplication. Both parameter vectors have the shape (D,) for a fully connected layer. Broadcasting allows their values to be applied consistently across all samples while preserving the original input tensor shape.

The scale parameter is commonly initialized to one, while the shift parameter is initialized to zero. This configuration initially preserves the standardized representation produced by the normalization operation. During training, the optimizer adjusts both parameters according to the gradients of the objective function. Their registration should follow the same parameter management interface used for weights and biases in other trainable layers.

A BatchNorm layer differs from ordinary linear and activation layers because it maintains both trainable parameters and persistent non-trainable state. Gamma and beta are updated through gradient-based optimization, whereas running means and running variances are updated through statistical observations. A well-designed framework must distinguish these categories to prevent optimizers from incorrectly modifying the accumulated normalization statistics.

Running statistics provide the information required to perform normalization during evaluation and inference. Instead of depending on the statistical properties of an arbitrary inference batch, BatchNorm uses estimates accumulated during training. This behavior allows individual samples to be processed consistently and prevents predictions from changing merely because different samples are grouped together within an evaluation batch.

Running statistics are commonly updated using an exponential moving average. If the momentum coefficient m represents the contribution of the previous running mean, the update is expressed as μ_running = m × μ_running + (1 - m) × μ_batch. The running variance follows a corresponding update rule. Momentum conventions differ among frameworks, so a from-scratch implementation should explicitly document its selected definition.

The distinction between biased and unbiased variance estimation must also be considered when maintaining running statistics. Training-time normalization commonly uses the population-style variance calculated by dividing the squared deviations by N. Some established frameworks apply an unbiased variance correction when updating the running variance. The selected convention should remain consistent with the intended framework behavior and be covered by numerical validation.

During training mode, BatchNorm calculates statistics from the current mini-batch, normalizes the input, applies the learnable affine transformation, and updates its running statistics. During evaluation mode, it uses the stored running mean and running variance without updating them. Correct mode management is essential because these two execution paths have different statistical dependencies and produce different computational behavior.

The base module interface should provide a consistent mechanism for switching between training and evaluation modes. When a composite model changes its execution mode, the corresponding state should propagate recursively to all registered child modules. This design ensures that BatchNorm and dropout layers behave appropriately throughout the architecture without requiring manual configuration of every individual layer.

Backward propagation through BatchNorm requires calculating gradients with respect to gamma, beta, and the original input tensor. If the upstream gradient is represented by G, the gradient of beta is obtained by summing G across the batch dimension. The gradient of gamma is calculated by summing the element-wise product of G and the cached normalized input across the same dimension.

The input gradient is more complex because the batch mean and variance depend on all samples within each normalized feature. Consequently, changing one input value affects the normalized representations of other samples in the same batch. A correct backward implementation must account for the direct normalization operation and the indirect gradient contributions introduced by the mean and variance calculations.

An efficient training-mode backward formulation can be expressed using H = G ⊙ γ, where H represents the gradient with respect to the normalized input. The input gradient is calculated as dX = inv_std ⊙ [H - mean(H) - X̂ ⊙ mean(H ⊙ X̂)], where inv_std = 1 / sqrt(σ² + ε). Both mean operations are performed across the batch dimension while preserving broadcasting compatibility.

During evaluation-mode backward computation, if supported by the framework, the running mean and variance are treated as fixed values rather than statistics derived from the current input. The input gradient is therefore obtained by multiplying the upstream gradient by gamma and the inverse standard deviation calculated from the running variance. The training-mode derivative must not be applied to this fixed-statistics execution path.

Cache management is essential for implementing BatchNorm correctly and efficiently. The layer should retain the normalized input, inverse standard deviation, and other information required by its selected backward formulation. These cached values represent temporary execution state and must remain distinct from persistent running statistics. Reusing a layer across multiple computational paths may require separate execution contexts to preserve gradient correctness.

BatchNorm is commonly positioned after a linear or convolutional transformation and before a nonlinear activation function. A preceding bias parameter can often be omitted because subtracting the batch mean cancels a constant feature-wise offset during training, while beta provides a learnable shift. However, layer ordering and bias configuration should remain explicit architectural decisions rather than assumptions embedded within the normalization layer.

The effectiveness of batch normalization depends partly on the number and statistical diversity of samples used to estimate batch statistics. Very small batches can produce noisy estimates, and a fully connected BatchNorm layer receiving only one sample cannot obtain meaningful within-batch feature variance. Alternative normalization techniques, such as layer normalization or group normalization, may be more appropriate under these conditions.

Extending BatchNorm to convolutional architectures requires adapting the normalization axes to the tensor layout. For an input tensor with the shape (N, C, H, W), normalization is commonly performed across the batch and spatial dimensions for each channel independently. The trainable parameters and running statistics therefore contain C elements, while broadcasting applies them across the corresponding batch and spatial positions.

Numerical validation should verify normalized activation statistics, affine parameter behavior, running-statistic updates, and the distinction between training and evaluation modes. Analytical gradients should be compared with numerical gradient approximations using controlled inputs and consistent state management. Reliable BatchNorm implementation establishes a reusable foundation for deeper neural networks by integrating statistical computation, parameter optimization, persistent state management, and efficient backward propagation.

배치 정규화(Batch Normalization)는 일반적으로 BatchNorm으로 축약되며, 신경망 학습(Neural Network Training)의 안정성(Stability)과 효율성(Efficiency)을 향상시키기 위해 설계된 정규화 기법(Normalization Technique)이다. 배치 정규화는 미니배치(Mini-batch)에서 계산된 통계적 정보(Statistical Information)를 사용하여 중간 활성화 값(Intermediate Activation)을 변환하고, 이후 학습 가능한 아핀 변환(Learnable Affine Transformation)을 적용한다. 신경망을 처음부터 구현할 때(From Scratch), BatchNorm은 통계적 정규화(Statistical Normalization), 학습 가능한 매개변수(Trainable Parameter), 영속적 상태(Persistent State), 실행 모드(Execution Mode)와 관련된 중요한 개념을 도입한다.

배치 정규화의 근본적인 동기(Fundamental Motivation)는 활성화 값이 연속적인 계층을 통해 전파될 때 그 수치적 분포(Numerical Distribution)를 제어하는 것이다. 학습 과정에서 매개변수 갱신(Parameter Update)은 이전 연산 모듈(Computational Module)에서 생성된 표현(Representation)을 지속적으로 변경한다. 이러한 변화는 후속 계층(Subsequent Layer)의 최적화 동작(Optimization Behavior)에 영향을 미칠 수 있다. BatchNorm은 활성화 값의 크기(Activation Magnitude)를 제어하고 학습 과정의 조건화(Conditioning)를 개선하기 위한 메커니즘을 제공한다.

배치 정규화는 원래 내부 공변량 변화(Internal Covariate Shift)라는 개념에 의해 제안되었지만, 그 실질적인 이점이 활성화 분포(Activation Distribution)의 변화를 감소시키는 것만으로 설명되는 것은 아니다. BatchNorm은 최적화 지형(Optimization Landscape)의 매끄러움(Smoothness)을 향상시키고 특정 매개변수 구성(Parameter Configuration)에 대한 민감도(Sensitivity)를 감소시킬 수도 있다. 따라서 배치 정규화의 효과는 통계적 정규화와 보다 광범위한 최적화 동역학(Optimization Dynamics)의 관점에서 함께 이해되어야 한다.

일반적인 완전 연결 신경망(Fully Connected Neural Network)에서 BatchNorm 계층의 입력은 (N, D) 형태(Shape)를 가진 텐서(Tensor) X로 표현할 수 있으며, 여기서 N은 배치 크기(Batch Size)를 나타내고 D는 특성(Feature)의 개수를 나타낸다. 정규화는 배치 차원(Batch Dimension)에 걸쳐 각 특성에 대해 독립적으로 수행된다. 결과적으로 각 특성은 서로 관련 없는 특성 차원(Feature Dimension)의 정보를 결합하지 않고 자체적인 통계적 평균(Statistical Mean)과 분산(Variance)을 확보한다.

학습 과정에서 배치 정규화의 첫 번째 단계는 현재 미니배치에 포함된 모든 샘플(Sample)에 걸쳐 각 입력 특성(Input Feature)의 평균(Mean)을 계산하는 것이다. 이러한 연산은 D개의 원소(Element)를 가진 평균 벡터(Mean Vector)를 생성한다. 각 입력 값에서 대응하는 평균을 차감하면 특성 분포(Feature Distribution)의 중심이 0으로 이동한다. 벡터화된 축약 연산(Vectorized Reduction Operation)과 브로드캐스팅 연산(Broadcasting Operation)을 사용하면 개별 샘플에 대한 명시적인 반복 처리 없이 이러한 변환을 효율적으로 구현할 수 있다.

두 번째 단계에서는 원래 입력 값과 이에 대응하는 배치 평균(Batch Mean) 사이의 차이를 제곱하여 각 특성의 분산을 계산한다. 일반적인 학습 시점 구현(Training-time Implementation)은 배치 전체에 걸친 제곱 편차(Squared Deviation)의 평균을 사용한다. 결과 분산 벡터(Variance Vector)는 각 특성의 산포도(Dispersion)를 나타내며, 중심화된 활성화 값(Centered Activation)의 크기를 조절하는 데 필요한 통계적 정보를 제공한다.

중심화된 입력(Centered Input)은 대응하는 분산에 작은 양의 상수인 엡실론(Epsilon)을 더한 후 제곱근(Square Root)을 계산하고, 그 값으로 나누어 정규화된다. 배치 평균을 μ로 표현하고 배치 분산(Batch Variance)을 σ²으로 표현하면 정규화된 입력(Normalized Input)은 X̂ = (X - μ) / sqrt(σ² + ε)로 표현된다. 결과 특성은 엡실론과 부동소수점 정밀도(Floating-point Precision)의 영향에 따라 근사적으로 평균이 0이고 분산이 1인 특성(Zero Mean and Unit Variance)을 가진다.

엡실론 상수(Epsilon Constant)는 미니배치 내에서 특정 특성이 극단적으로 작거나 심지어 0인 분산을 나타낼 수 있기 때문에 수치적 안정성(Numerical Stability)을 확보하는 데 필수적이다. 엡실론이 없으면 정규화 과정에서 0으로 나누는 연산(Division by Zero)이나 지나치게 큰 스케일링 계수(Scaling Factor)가 발생할 수 있다. 엡실론은 설정 가능해야 하지만 반드시 양수로 유지되어야 한다. 그 값은 수치적 보호(Numerical Protection)와 의도된 통계적 정규화의 불필요한 왜곡(Distortion) 사이에서 균형을 유지해야 한다.

정규화만 적용하면 중간 특성(Intermediate Feature)을 표준화된 분포(Standardized Distribution)로 강제함으로써 신경망의 표현 유연성(Representational Flexibility)이 제한될 수 있다. BatchNorm은 정규화된 각 특성에 대해 두 개의 학습 가능한 매개변수를 도입하여 이러한 한계를 해결한다. 스케일 매개변수(Scale Parameter)인 감마(Gamma)는 정규화된 활성화 값의 크기를 제어하고, 이동 매개변수(Shift Parameter)인 베타(Beta)는 조정 가능한 오프셋(Adjustable Offset)을 도입하여 신경망이 적절한 출력 분포(Output Distribution)를 학습할 수 있도록 한다.

BatchNorm 계층의 최종 출력은 Y = γ ⊙ X̂ + β로 계산되며, 여기서 γ는 학습 가능한 스케일 벡터(Learnable Scale Vector), β는 학습 가능한 이동 벡터(Learnable Shift Vector), ⊙는 원소별 곱셈(Element-wise Multiplication)을 나타낸다. 완전 연결 계층(Fully Connected Layer)에서 두 매개변수 벡터는 모두 (D,) 형태를 가진다. 브로드캐스팅(Broadcasting)을 사용하면 원래 입력 텐서 형태(Input Tensor Shape)를 유지하면서 모든 샘플에 이러한 값을 일관되게 적용할 수 있다.

스케일 매개변수는 일반적으로 1로 초기화되며, 이동 매개변수는 0으로 초기화된다. 이러한 구성(Configuration)은 정규화 연산(Normalization Operation)에 의해 생성된 표준화된 표현(Standardized Representation)을 초기 상태에서 그대로 유지한다. 학습 과정에서 최적화기(Optimizer)는 목적 함수(Objective Function)의 기울기(Gradient)에 따라 두 매개변수를 조정한다. 이러한 매개변수의 등록(Registration)은 다른 학습 가능한 계층에서 가중치(Weight)와 편향(Bias)을 관리하는 데 사용되는 동일한 매개변수 관리 인터페이스(Parameter Management Interface)를 따라야 한다.

BatchNorm 계층은 학습 가능한 매개변수와 영속적 비학습 상태(Persistent Non-trainable State)를 모두 유지한다는 점에서 일반적인 선형 계층(Linear Layer) 및 활성화 계층(Activation Layer)과 다르다. 감마와 베타는 기울기 기반 최적화(Gradient-based Optimization)를 통해 갱신되는 반면, 이동 평균(Running Mean)과 이동 분산(Running Variance)은 통계적 관측(Statistical Observation)을 통해 갱신된다. 잘 설계된 프레임워크는 최적화기가 누적된 정규화 통계량(Accumulated Normalization Statistics)을 잘못 수정하지 않도록 이러한 범주를 명확하게 구분해야 한다.

이동 통계량(Running Statistics)은 평가(Evaluation) 및 추론(Inference) 과정에서 정규화를 수행하는 데 필요한 정보를 제공한다. BatchNorm은 임의의 추론 배치(Inference Batch)가 가진 통계적 특성(Statistical Property)에 의존하는 대신 학습 과정에서 누적된 추정값(Accumulated Estimate)을 사용한다. 이러한 동작은 개별 샘플이 일관되게 처리될 수 있도록 하며, 평가 배치(Evaluation Batch) 내에서 서로 다른 샘플이 함께 그룹화된다는 이유만으로 예측 결과(Prediction Result)가 변경되는 것을 방지한다.

이동 통계량은 일반적으로 지수 이동 평균(Exponential Moving Average)을 사용하여 갱신된다. 모멘텀 계수(Momentum Coefficient) m이 이전 이동 평균의 기여도를 나타내는 경우, 갱신 공식(Update Formula)은 μ_running = m × μ_running + (1 - m) × μ_batch로 표현된다. 이동 분산 역시 이에 대응하는 갱신 규칙(Update Rule)을 따른다. 모멘텀 규약(Momentum Convention)은 프레임워크마다 다르므로 처음부터 구현하는 프레임워크(From-scratch Framework)는 선택한 정의를 명시적으로 문서화해야 한다.

이동 통계량을 유지할 때는 편향 분산 추정(Biased Variance Estimation)과 불편향 분산 추정(Unbiased Variance Estimation)의 차이도 고려해야 한다. 학습 시점 정규화(Training-time Normalization)는 일반적으로 제곱 편차의 합을 N으로 나누어 계산한 모집단 방식의 분산(Population-style Variance)을 사용한다. 일부 확립된 프레임워크(Established Framework)는 이동 분산을 갱신할 때 불편향 분산 보정(Unbiased Variance Correction)을 적용한다. 선택된 규약은 의도된 프레임워크 동작과 일관성을 유지해야 하며 수치적 검증(Numerical Validation)의 대상에 포함되어야 한다.

학습 모드(Training Mode)에서 BatchNorm은 현재 미니배치의 통계량을 계산하고, 입력을 정규화하며, 학습 가능한 아핀 변환을 적용하고, 이동 통계량을 갱신한다. 평가 모드(Evaluation Mode)에서는 저장된 이동 평균과 이동 분산을 갱신하지 않고 그대로 사용한다. 이러한 두 실행 경로(Execution Path)는 서로 다른 통계적 의존성(Statistical Dependency)을 가지며 서로 다른 연산 동작(Computational Behavior)을 생성하기 때문에 올바른 모드 관리(Mode Management)가 필수적이다.

기본 모듈 인터페이스(Base Module Interface)는 학습 모드와 평가 모드 사이를 전환하기 위한 일관된 메커니즘을 제공해야 한다. 복합 모델(Composite Model)이 실행 모드를 변경하면 대응하는 상태(State)는 등록된 모든 하위 모듈(Child Module)로 재귀적으로 전파(Recursive Propagation)되어야 한다. 이러한 설계는 모든 개별 계층을 수동으로 설정하지 않고도 BatchNorm과 드롭아웃 계층(Dropout Layer)이 전체 아키텍처에서 적절하게 동작하도록 보장한다.

BatchNorm을 통한 역전파(Backward Propagation)는 감마, 베타, 원래 입력 텐서(Original Input Tensor)에 대한 기울기를 계산해야 한다. 상류 기울기(Upstream Gradient)를 G라고 표현하면 베타에 대한 기울기는 배치 차원에 걸쳐 G를 합산함으로써 얻어진다. 감마에 대한 기울기는 G와 캐시된 정규화 입력(Cached Normalized Input)의 원소별 곱(Element-wise Product)을 동일한 차원에 걸쳐 합산하여 계산한다.

입력 기울기(Input Gradient)는 배치 평균과 분산이 정규화된 각 특성 내의 모든 샘플에 의존하기 때문에 더욱 복잡하다. 결과적으로 하나의 입력 값을 변경하면 동일한 배치 내의 다른 샘플이 가진 정규화된 표현(Normalized Representation)에도 영향을 미친다. 올바른 역전파 구현(Backward Implementation)은 직접적인 정규화 연산뿐만 아니라 평균 및 분산 계산에 의해 도입되는 간접적인 기울기 기여분(Indirect Gradient Contribution)까지 고려해야 한다.

효율적인 학습 모드 역전파 공식(Training-mode Backward Formulation)은 H = G ⊙ γ를 사용하여 표현할 수 있으며, 여기서 H는 정규화된 입력에 대한 기울기를 나타낸다. 입력 기울기는 dX = inv_std ⊙ [H - mean(H) - X̂ ⊙ mean(H ⊙ X̂)]로 계산되며, 여기서 inv_std = 1 / sqrt(σ² + ε)는 표준편차의 역수(Inverse Standard Deviation)를 나타낸다. 두 평균 연산(Mean Operation)은 브로드캐스팅 호환성(Broadcasting Compatibility)을 유지하면서 배치 차원에 걸쳐 수행된다.

프레임워크에서 평가 모드 역전파 연산(Evaluation-mode Backward Computation)을 지원하는 경우 이동 평균과 이동 분산은 현재 입력에서 도출되는 통계량이 아니라 고정된 값(Fixed Value)으로 취급된다. 따라서 입력 기울기는 상류 기울기에 감마와 이동 분산으로부터 계산된 표준편차의 역수를 곱함으로써 얻어진다. 이러한 고정 통계량 실행 경로(Fixed-statistics Execution Path)에는 학습 모드 미분(Training-mode Derivative)을 적용해서는 안 된다.

캐시 관리(Cache Management)는 BatchNorm을 정확하고 효율적으로 구현하기 위해 필수적이다. 계층은 정규화된 입력, 표준편차의 역수, 선택된 역전파 공식에 필요한 기타 정보를 보존해야 한다. 이러한 캐시된 값(Cached Value)은 임시 실행 상태(Temporary Execution State)를 나타내며 영속적 이동 통계량(Persistent Running Statistics)과 명확하게 구분되어야 한다. 여러 연산 경로(Computational Path)에서 계층을 재사용하는 경우 기울기 정확성(Gradient Correctness)을 유지하기 위해 별도의 실행 문맥(Execution Context)이 필요할 수 있다.

BatchNorm은 일반적으로 선형 변환(Linear Transformation) 또는 합성곱 변환(Convolutional Transformation) 이후이면서 비선형 활성화 함수(Nonlinear Activation Function) 이전에 배치된다. 학습 과정에서 배치 평균을 차감하면 특성별 상수 오프셋(Constant Feature-wise Offset)이 상쇄되고 베타가 학습 가능한 이동 값을 제공하므로 이전 계층의 편향 매개변수(Bias Parameter)는 흔히 생략할 수 있다. 그러나 계층 순서(Layer Ordering)와 편향 설정(Bias Configuration)은 정규화 계층 내부에 내재된 가정이 아니라 명시적인 아키텍처 설계 결정(Architectural Design Decision)으로 유지되어야 한다.

배치 정규화의 효과는 배치 통계량(Batch Statistics)을 추정하는 데 사용되는 샘플의 개수와 통계적 다양성(Statistical Diversity)에 부분적으로 의존한다. 매우 작은 배치(Very Small Batch)는 잡음이 많은 추정값(Noisy Estimate)을 생성할 수 있으며, 단일 샘플만 수신하는 완전 연결 BatchNorm 계층은 배치 내부의 의미 있는 특성 분산(Within-batch Feature Variance)을 확보할 수 없다. 이러한 조건에서는 계층 정규화(Layer Normalization) 또는 그룹 정규화(Group Normalization)와 같은 대체 정규화 기법(Alternative Normalization Technique)이 더욱 적합할 수 있다.

BatchNorm을 합성곱 신경망 아키텍처(Convolutional Neural Network Architecture)로 확장하려면 정규화 축(Normalization Axis)을 텐서 배치 구조(Tensor Layout)에 맞게 조정해야 한다. (N, C, H, W) 형태의 입력 텐서(Input Tensor)에서 정규화는 일반적으로 각 채널(Channel)에 대해 독립적으로 배치 차원과 공간 차원(Spatial Dimension)에 걸쳐 수행된다. 따라서 학습 가능한 매개변수와 이동 통계량은 각각 C개의 원소를 포함하며, 브로드캐스팅은 대응하는 배치 및 공간 위치(Spatial Position) 전체에 이러한 값을 적용한다.

수치적 검증은 정규화된 활성화 통계량(Normalized Activation Statistics), 아핀 매개변수 동작(Affine Parameter Behavior), 이동 통계량 갱신(Running-statistic Update), 학습 모드와 평가 모드 사이의 구분을 검증해야 한다. 해석적 기울기(Analytical Gradient)는 통제된 입력(Controlled Input)과 일관된 상태 관리(State Management)를 사용하여 수치적 기울기 근사(Numerical Gradient Approximation)와 비교되어야 한다. 신뢰성 높은 BatchNorm 구현은 통계적 연산(Statistical Computation), 매개변수 최적화(Parameter Optimization), 영속적 상태 관리(Persistent State Management), 효율적인 역전파(Efficient Backward Propagation)를 통합함으로써 더욱 깊은 신경망(Deeper Neural Network)을 구축하기 위한 재사용 가능한 기반(Reusable Foundation)을 확립한다.

## 02.07 LayerNorm [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Layer normalization, commonly abbreviated as LayerNorm, is a normalization technique that standardizes intermediate activations across selected feature dimensions within each individual sample. Unlike batch normalization, which calculates statistics across multiple samples, LayerNorm operates independently of the batch dimension. This characteristic makes it particularly suitable for sequence models, Transformer architectures, and neural networks operating with variable batch sizes.

The fundamental motivation behind layer normalization is to regulate the numerical scale of internal representations without introducing dependencies between independent training samples. In deep neural networks, successive transformations can produce activations with substantially different magnitudes and statistical properties. LayerNorm provides a consistent normalization mechanism that can improve optimization stability while preserving sample-level computational independence.

The principal difference between LayerNorm and BatchNorm concerns the dimensions over which statistical information is calculated. BatchNorm typically normalizes each feature across multiple samples, whereas LayerNorm normalizes multiple features within an individual sample. Consequently, the statistical quantities used by LayerNorm depend only on the corresponding input representation rather than on the composition of the surrounding mini-batch.

For a fully connected neural network, the input tensor X can be represented with the shape (N, D), where N denotes the batch size and D denotes the number of features. LayerNorm calculates a separate mean and variance for each of the N samples by reducing across the feature dimension. The resulting statistical quantities can be represented with the shape (N, 1), allowing efficient broadcasting across the original input tensor.

The first step of layer normalization is to calculate the arithmetic mean of the features belonging to each sample. This mean is obtained by summing the D feature values and dividing the result by D. Subtracting the corresponding mean from every feature produces a centered representation. Unlike batch normalization, this operation does not require statistical information from other samples processed during the same forward execution.

The second step calculates the variance of the centered features within each sample. The variance is obtained by averaging the squared differences between the original feature values and their corresponding sample mean. This population-style variance describes the dispersion of the representation across the normalized dimensions and provides the information required to regulate the numerical scale of its individual elements.

The centered input is normalized by dividing it by the square root of the variance plus a small positive constant epsilon. If the sample mean is denoted by μ and its variance by σ², the normalized representation is expressed as X̂ = (X - μ) / sqrt(σ² + ε). This transformation produces features with approximately zero mean and unit variance, subject to the magnitude of epsilon and floating-point precision.

The epsilon constant protects the normalization operation against numerical instability when the variance becomes extremely small or zero. Without this protection, the denominator could approach zero and produce excessively large values or undefined numerical results. A from-scratch implementation should expose epsilon as a configurable positive value and apply it consistently during both forward and backward computations.

LayerNorm introduces learnable affine parameters to preserve the representational flexibility of the neural network. The scale parameter gamma determines the magnitude of each normalized feature, while the shift parameter beta introduces an adjustable offset. These parameters allow the network to learn feature-specific transformations rather than permanently restricting its internal representations to standardized distributions.

The final output of the LayerNorm operation is expressed as Y = γ ⊙ X̂ + β, where γ represents the learnable scale parameter, β represents the learnable shift parameter, and ⊙ denotes element-wise multiplication. For an input tensor with the shape (N, D), both parameter vectors typically have the shape (D,). Broadcasting applies these parameters consistently across all samples while preserving the original tensor shape.

The scale parameter is conventionally initialized to one, while the shift parameter is initialized to zero. This configuration initially preserves the standardized representation generated by the normalization operation. During training, both parameters are adjusted through gradient-based optimization and should be registered using the same parameter management interface established for linear layers and other trainable computational modules.

Unlike BatchNorm, LayerNorm does not require running means or running variances to support inference. Statistical information is calculated directly from the current input during every forward execution. Consequently, the mathematical operations performed during training and evaluation are identical when the parameters and input values remain unchanged. This property simplifies persistent state management and reduces execution-mode dependencies.

A LayerNorm implementation should support normalization across configurable feature dimensions rather than being restricted to two-dimensional input tensors. For example, an input tensor representing a sequence may have the shape (N, T, D), where T denotes the sequence length. Normalizing across the final feature dimension independently standardizes each token representation without combining statistics across different samples or sequence positions.

More general implementations allow multiple trailing dimensions to be normalized simultaneously through a normalized-shape configuration. The shape of the learnable affine parameters should correspond to the dimensions being normalized. Explicit validation of these dimensions prevents incorrect broadcasting and unintended statistical reductions, particularly when the layer is integrated into architectures that process multidimensional representations.

The forward method should calculate the mean, centered input, variance, inverse standard deviation, normalized representation, and affine output using vectorized numerical operations. Reduction operations should preserve the normalized dimensions where necessary to maintain broadcasting compatibility. This approach avoids unnecessary iteration and provides a computational structure that can be extended from NumPy to accelerated tensor-processing backends.

Backward propagation through LayerNorm requires calculating gradients with respect to the scale parameter, shift parameter, and original input tensor. If the upstream gradient is represented by G, the gradient of beta is obtained by summing G across the dimensions over which beta is broadcast. The gradient of gamma is calculated by summing the element-wise product of G and the normalized input across those same dimensions.

The input gradient is more complex because the mean and variance depend on all features within each normalization group. Changing one input feature influences the normalized values of other features belonging to the same group. Therefore, backward propagation must account for both the direct effect of input scaling and the indirect gradient contributions associated with the statistical normalization operations.

An efficient backward formulation defines H = G ⊙ γ as the gradient with respect to the normalized representation. The input gradient is then calculated as dX = inv_std ⊙ [H - mean(H) - X̂ ⊙ mean(H ⊙ X̂)], where inv_std = 1 / sqrt(σ² + ε). Both mean operations are performed across the normalized feature dimensions rather than across the batch dimension.

Although the backward formulations of LayerNorm and BatchNorm have similar mathematical structures, their reduction axes differ fundamentally. BatchNorm introduces gradient dependencies between samples belonging to the same normalization group, whereas LayerNorm introduces dependencies between features within an individual representation. Correct axis management is therefore essential for maintaining the intended mathematical behavior.

Cache management should preserve the normalized input and inverse standard deviation required by the backward computation. These quantities represent temporary execution state rather than trainable parameters or persistent statistical information. When the same LayerNorm instance participates in multiple forward executions before backward propagation, separate computational contexts may be required to prevent cached information from being overwritten.

LayerNorm is particularly important in Transformer architectures, where it is commonly integrated with attention mechanisms, feedforward networks, and residual connections. Each token representation can be normalized independently across its embedding dimensions. This behavior allows normalization to remain consistent when processing sequences of different lengths, individual tokens, or batches containing varying numbers of samples.

The placement of LayerNorm relative to residual connections influences the optimization behavior of deep Transformer networks. Post-normalization applies LayerNorm after combining a residual connection with the output of a computational sublayer. Pre-normalization applies LayerNorm before the sublayer transformation. These architectural patterns can produce different gradient propagation characteristics and training stability.

Numerical precision becomes especially important when LayerNorm processes low-precision tensors or representations containing large numerical values. Computing means and variances in higher precision can reduce rounding errors and prevent overflow during intermediate calculations. A framework supporting mixed-precision training should define explicit accumulation and output data-type policies for normalization operations.

Numerical validation should confirm that normalized representations have approximately zero mean and unit variance along the intended dimensions. Tests should examine constant inputs, small feature dimensions, multidimensional tensors, and different batch sizes. Gradient checking should compare analytical derivatives against numerical approximations, while sample-independence tests should verify that unrelated batch elements do not influence the normalized output.

A reliable LayerNorm implementation establishes a reusable foundation for modern neural network architectures by integrating statistical normalization, learnable affine transformations, configurable reduction axes, and efficient backward propagation. Its independence from batch statistics simplifies inference and supports flexible computational structures, making it an essential component of neural networks developed from scratch.

계층 정규화(Layer Normalization)는 일반적으로 LayerNorm으로 축약되며, 개별 샘플(Sample) 내부에서 선택된 특성 차원(Feature Dimension)에 걸쳐 중간 활성화 값(Intermediate Activation)을 표준화하는 정규화 기법(Normalization Technique)이다. 여러 샘플에 걸쳐 통계량을 계산하는 배치 정규화(Batch Normalization)와 달리 LayerNorm은 배치 차원(Batch Dimension)과 독립적으로 동작한다. 이러한 특성은 시퀀스 모델(Sequence Model), 트랜스포머 아키텍처(Transformer Architecture), 가변적인 배치 크기(Variable Batch Size)로 동작하는 신경망에 특히 적합하다.

계층 정규화의 근본적인 동기(Fundamental Motivation)는 독립적인 학습 샘플(Training Sample) 사이에 의존성을 도입하지 않으면서 내부 표현(Internal Representation)의 수치적 크기(Numerical Scale)를 제어하는 것이다. 심층 신경망(Deep Neural Network)에서 연속적인 변환(Successive Transformation)은 상당히 다른 크기와 통계적 특성(Statistical Property)을 가진 활성화 값을 생성할 수 있다. LayerNorm은 샘플 수준의 연산 독립성(Sample-level Computational Independence)을 유지하면서 최적화 안정성(Optimization Stability)을 향상시킬 수 있는 일관된 정규화 메커니즘(Normalization Mechanism)을 제공한다.

LayerNorm과 BatchNorm 사이의 주요 차이점은 통계적 정보(Statistical Information)가 계산되는 차원에 있다. BatchNorm은 일반적으로 여러 샘플에 걸쳐 각 특성을 정규화하는 반면, LayerNorm은 개별 샘플 내부의 여러 특성을 정규화한다. 결과적으로 LayerNorm에서 사용되는 통계량(Statistical Quantity)은 주변 미니배치(Mini-batch)의 구성에 의존하지 않고 해당 입력 표현(Input Representation)에만 의존한다.

완전 연결 신경망(Fully Connected Neural Network)에서 입력 텐서(Input Tensor) X는 (N, D) 형태(Shape)로 표현할 수 있으며, 여기서 N은 배치 크기(Batch Size)를 나타내고 D는 특성(Feature)의 개수를 나타낸다. LayerNorm은 특성 차원에 대한 축약 연산(Reduction Operation)을 통해 N개의 각 샘플에 대해 개별적인 평균(Mean)과 분산(Variance)을 계산한다. 결과 통계량은 (N, 1) 형태로 표현할 수 있으며, 이를 통해 원래 입력 텐서 전체에 걸쳐 효율적인 브로드캐스팅(Broadcasting)을 수행할 수 있다.

계층 정규화의 첫 번째 단계는 각 샘플에 속하는 특성들의 산술 평균(Arithmetic Mean)을 계산하는 것이다. 이러한 평균은 D개의 특성 값을 합산하고 그 결과를 D로 나누어 얻어진다. 모든 특성에서 대응하는 평균을 차감하면 중심화된 표현(Centered Representation)이 생성된다. 배치 정규화와 달리 이러한 연산은 동일한 순전파 실행(Forward Execution) 과정에서 처리되는 다른 샘플의 통계적 정보를 필요로 하지 않는다.

두 번째 단계에서는 각 샘플 내부에서 중심화된 특성(Centered Feature)의 분산을 계산한다. 분산은 원래 특성 값(Original Feature Value)과 이에 대응하는 샘플 평균(Sample Mean) 사이의 차이를 제곱하고 그 평균을 계산하여 얻어진다. 이러한 모집단 방식의 분산(Population-style Variance)은 정규화된 차원(Normalized Dimension)에 걸친 표현의 산포도(Dispersion)를 나타내며, 개별 원소(Element)의 수치적 크기를 제어하는 데 필요한 정보를 제공한다.

중심화된 입력(Centered Input)은 분산에 작은 양의 상수인 엡실론(Epsilon)을 더한 후 제곱근(Square Root)을 계산하고, 그 값으로 나누어 정규화된다. 샘플 평균을 μ로 표현하고 분산을 σ²으로 표현하면 정규화된 표현(Normalized Representation)은 X̂ = (X - μ) / sqrt(σ² + ε)로 표현된다. 이러한 변환은 엡실론의 크기와 부동소수점 정밀도(Floating-point Precision)의 영향에 따라 근사적으로 평균이 0이고 분산이 1인 특성(Zero Mean and Unit Variance)을 생성한다.

엡실론 상수(Epsilon Constant)는 분산이 극단적으로 작아지거나 0이 될 때 발생할 수 있는 수치적 불안정성(Numerical Instability)으로부터 정규화 연산(Normalization Operation)을 보호한다. 이러한 보호가 없으면 분모(Denominator)가 0에 가까워져 지나치게 큰 값이나 정의되지 않은 수치적 결과(Undefined Numerical Result)를 생성할 수 있다. 처음부터 구현하는 방식(From-scratch Implementation)은 엡실론을 설정 가능한 양수 값(Configurable Positive Value)으로 제공하고 순전파 및 역전파 연산(Forward and Backward Computation) 모두에서 일관되게 적용해야 한다.

LayerNorm은 신경망의 표현 유연성(Representational Flexibility)을 유지하기 위해 학습 가능한 아핀 매개변수(Learnable Affine Parameter)를 도입한다. 스케일 매개변수(Scale Parameter)인 감마(Gamma)는 정규화된 각 특성의 크기를 결정하고, 이동 매개변수(Shift Parameter)인 베타(Beta)는 조정 가능한 오프셋(Adjustable Offset)을 도입한다. 이러한 매개변수는 신경망의 내부 표현을 표준화된 분포(Standardized Distribution)로 영구적으로 제한하는 대신 특성별 변환(Feature-specific Transformation)을 학습할 수 있도록 한다.

LayerNorm 연산의 최종 출력(Final Output)은 Y = γ ⊙ X̂ + β로 표현되며, 여기서 γ는 학습 가능한 스케일 매개변수(Learnable Scale Parameter), β는 학습 가능한 이동 매개변수(Learnable Shift Parameter), ⊙는 원소별 곱셈(Element-wise Multiplication)을 나타낸다. (N, D) 형태의 입력 텐서에서 두 매개변수 벡터(Parameter Vector)는 일반적으로 (D,) 형태를 가진다. 브로드캐스팅은 원래 텐서 형태(Tensor Shape)를 유지하면서 모든 샘플에 이러한 매개변수를 일관되게 적용한다.

스케일 매개변수는 일반적으로 1로 초기화(Initialization)되며, 이동 매개변수는 0으로 초기화된다. 이러한 구성(Configuration)은 정규화 연산에 의해 생성된 표준화된 표현(Standardized Representation)을 초기 상태에서 그대로 유지한다. 학습 과정에서 두 매개변수는 기울기 기반 최적화(Gradient-based Optimization)를 통해 조정되며, 선형 계층(Linear Layer)과 기타 학습 가능한 연산 모듈(Trainable Computational Module)을 위해 확립된 동일한 매개변수 관리 인터페이스(Parameter Management Interface)를 사용하여 등록되어야 한다.

BatchNorm과 달리 LayerNorm은 추론(Inference)을 지원하기 위해 이동 평균(Running Mean)이나 이동 분산(Running Variance)을 필요로 하지 않는다. 통계적 정보는 모든 순전파 실행에서 현재 입력(Current Input)으로부터 직접 계산된다. 결과적으로 매개변수와 입력 값이 변경되지 않는다면 학습(Training)과 평가(Evaluation) 과정에서 수행되는 수학적 연산(Mathematical Operation)은 동일하다. 이러한 특성은 영속적 상태 관리(Persistent State Management)를 단순화하고 실행 모드 의존성(Execution-mode Dependency)을 감소시킨다.

LayerNorm 구현은 2차원 입력 텐서(Two-dimensional Input Tensor)로 제한되는 대신 설정 가능한 특성 차원(Configurable Feature Dimension)에 걸친 정규화를 지원해야 한다. 예를 들어, 시퀀스(Sequence)를 나타내는 입력 텐서는 (N, T, D) 형태를 가질 수 있으며, 여기서 T는 시퀀스 길이(Sequence Length)를 나타낸다. 마지막 특성 차원(Final Feature Dimension)에 걸쳐 정규화를 수행하면 서로 다른 샘플이나 시퀀스 위치(Sequence Position)의 통계량을 결합하지 않고 각 토큰 표현(Token Representation)을 독립적으로 표준화할 수 있다.

더욱 일반화된 구현(Generalized Implementation)은 정규화 형태 설정(Normalized-shape Configuration)을 통해 여러 후행 차원(Trailing Dimension)을 동시에 정규화할 수 있도록 한다. 학습 가능한 아핀 매개변수의 형태는 정규화 대상 차원과 일치해야 한다. 이러한 차원에 대한 명시적 검증(Explicit Validation)은 잘못된 브로드캐스팅과 의도하지 않은 통계적 축약(Statistical Reduction)을 방지하며, 특히 다차원 표현(Multidimensional Representation)을 처리하는 아키텍처에 계층을 통합할 때 중요하다.

순전파 메서드(Forward Method)는 벡터화된 수치 연산(Vectorized Numerical Operation)을 사용하여 평균, 중심화된 입력, 분산, 표준편차의 역수(Inverse Standard Deviation), 정규화된 표현, 아핀 출력(Affine Output)을 계산해야 한다. 축약 연산은 브로드캐스팅 호환성(Broadcasting Compatibility)을 유지하기 위해 필요한 경우 정규화 대상 차원을 보존해야 한다. 이러한 접근 방식은 불필요한 반복 연산(Iteration)을 방지하며, NumPy에서 가속화된 텐서 처리 백엔드(Accelerated Tensor-processing Backend)로 확장할 수 있는 연산 구조(Computational Structure)를 제공한다.

LayerNorm을 통한 역전파(Backward Propagation)는 스케일 매개변수, 이동 매개변수, 원래 입력 텐서(Original Input Tensor)에 대한 기울기(Gradient)를 계산해야 한다. 상류 기울기(Upstream Gradient)를 G라고 표현하면 베타에 대한 기울기는 베타가 브로드캐스팅되는 차원에 걸쳐 G를 합산함으로써 얻어진다. 감마에 대한 기울기는 G와 정규화된 입력(Normalized Input)의 원소별 곱(Element-wise Product)을 동일한 차원에 걸쳐 합산하여 계산한다.

입력 기울기(Input Gradient)는 평균과 분산이 각 정규화 그룹(Normalization Group) 내부의 모든 특성에 의존하기 때문에 더욱 복잡하다. 하나의 입력 특성(Input Feature)을 변경하면 동일한 그룹에 속하는 다른 특성의 정규화된 값(Normalized Value)에도 영향을 미친다. 따라서 역전파는 입력 스케일링(Input Scaling)의 직접적인 효과뿐만 아니라 통계적 정규화 연산(Statistical Normalization Operation)과 관련된 간접적인 기울기 기여분(Indirect Gradient Contribution)까지 고려해야 한다.

효율적인 역전파 공식(Efficient Backward Formulation)은 H = G ⊙ γ를 정규화된 표현에 대한 기울기로 정의한다. 이후 입력 기울기는 dX = inv_std ⊙ [H - mean(H) - X̂ ⊙ mean(H ⊙ X̂)]로 계산되며, 여기서 inv_std = 1 / sqrt(σ² + ε)는 표준편차의 역수를 나타낸다. 두 평균 연산(Mean Operation)은 배치 차원이 아니라 정규화 대상 특성 차원(Normalized Feature Dimension)에 걸쳐 수행된다.

LayerNorm과 BatchNorm의 역전파 공식(Backward Formulation)은 유사한 수학적 구조(Mathematical Structure)를 가지지만, 축약 축(Reduction Axis)은 근본적으로 다르다. BatchNorm은 동일한 정규화 그룹에 속하는 샘플 사이에 기울기 의존성(Gradient Dependency)을 도입하는 반면, LayerNorm은 개별 표현 내부의 특성 사이에 의존성을 도입한다. 따라서 올바른 축 관리(Axis Management)는 의도된 수학적 동작(Mathematical Behavior)을 유지하는 데 필수적이다.

캐시 관리(Cache Management)는 역전파 연산에 필요한 정규화된 입력과 표준편차의 역수를 보존해야 한다. 이러한 값은 학습 가능한 매개변수나 영속적 통계 정보(Persistent Statistical Information)가 아니라 임시 실행 상태(Temporary Execution State)를 나타낸다. 동일한 LayerNorm 인스턴스(LayerNorm Instance)가 역전파 이전에 여러 순전파 실행에 참여하는 경우, 캐시된 정보(Cached Information)가 덮어쓰이는 것을 방지하기 위해 별도의 연산 문맥(Computational Context)이 필요할 수 있다.

LayerNorm은 트랜스포머 아키텍처에서 특히 중요하며, 일반적으로 어텐션 메커니즘(Attention Mechanism), 순방향 신경망(Feedforward Network), 잔차 연결(Residual Connection)과 함께 통합된다. 각 토큰 표현은 임베딩 차원(Embedding Dimension)에 걸쳐 독립적으로 정규화될 수 있다. 이러한 동작은 서로 다른 길이의 시퀀스, 개별 토큰(Token), 다양한 개수의 샘플을 포함하는 배치를 처리할 때에도 정규화의 일관성(Normalization Consistency)을 유지할 수 있도록 한다.

잔차 연결에 대한 LayerNorm의 상대적인 배치 위치(Placement)는 심층 트랜스포머 신경망(Deep Transformer Network)의 최적화 동작(Optimization Behavior)에 영향을 미친다. 사후 정규화(Post-normalization, Post-Norm)는 잔차 연결과 연산 하위 계층(Computational Sublayer)의 출력을 결합한 이후에 LayerNorm을 적용한다. 사전 정규화(Pre-normalization, Pre-Norm)는 하위 계층 변환(Sublayer Transformation) 이전에 LayerNorm을 적용한다. 이러한 아키텍처 패턴(Architectural Pattern)은 서로 다른 기울기 전파 특성(Gradient Propagation Characteristic)과 학습 안정성(Training Stability)을 나타낼 수 있다.

LayerNorm이 저정밀도 텐서(Low-precision Tensor) 또는 큰 수치 값을 포함하는 표현을 처리할 때 수치적 정밀도(Numerical Precision)는 특히 중요해진다. 더 높은 정밀도(Higher Precision)에서 평균과 분산을 계산하면 반올림 오차(Rounding Error)를 감소시키고 중간 계산(Intermediate Computation) 과정에서 발생하는 오버플로(Overflow)를 방지할 수 있다. 혼합 정밀도 학습(Mixed-precision Training)을 지원하는 프레임워크는 정규화 연산을 위한 명시적인 누적 연산 정책(Accumulation Policy)과 출력 데이터 유형 정책(Output Data-type Policy)을 정의해야 한다.

수치적 검증(Numerical Validation)은 정규화된 표현이 의도된 차원에 걸쳐 근사적으로 평균이 0이고 분산이 1인지를 확인해야 한다. 테스트는 상수 입력(Constant Input), 작은 특성 차원(Small Feature Dimension), 다차원 텐서(Multidimensional Tensor), 서로 다른 배치 크기를 검사해야 한다. 기울기 검증(Gradient Checking)은 해석적 미분(Analytical Derivative)을 수치적 근사(Numerical Approximation)와 비교해야 하며, 샘플 독립성 테스트(Sample-independence Test)는 서로 관련 없는 배치 원소(Batch Element)가 정규화된 출력에 영향을 미치지 않는지를 검증해야 한다.

신뢰성 높은 LayerNorm 구현은 통계적 정규화(Statistical Normalization), 학습 가능한 아핀 변환(Learnable Affine Transformation), 설정 가능한 축약 축(Configurable Reduction Axis), 효율적인 역전파(Efficient Backward Propagation)를 통합함으로써 현대적인 신경망 아키텍처(Modern Neural Network Architecture)를 위한 재사용 가능한 기반(Reusable Foundation)을 확립한다. 배치 통계량(Batch Statistics)에 대한 독립성(Independence)은 추론을 단순화하고 유연한 연산 구조(Flexible Computational Structure)를 지원하므로, LayerNorm은 처음부터 개발하는 신경망(Neural Network Developed from Scratch)의 필수적인 구성 요소(Essential Component)가 된다.

## 02.08 Sequential Container [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

A sequential container is a modular computational structure that organizes multiple neural network layers into an ordered execution pipeline. Instead of requiring developers to invoke every layer independently, it encapsulates a collection of computational modules behind a unified interface. This abstraction simplifies model construction, forward propagation, backward propagation, parameter management, and the organization of reusable neural network architectures.

The fundamental motivation behind a sequential container is to separate architectural composition from the implementation of individual layers. Linear transformations, activation functions, dropout, and normalization layers each define their own computational behavior. A sequential container combines these independent components into a complete processing pipeline without requiring knowledge of their internal mathematical operations.

In a conventional sequential architecture, the output of each layer becomes the input of the immediately following layer. If a model contains L computational layers, the input tensor X passes through the first layer, producing an intermediate representation that is subsequently processed by the remaining layers. The final output represents the composition of all transformations defined within the ordered collection.

A sequential container should inherit from the base module class established within the minimal neural network framework. This inheritance allows the container to expose the same forward, backward, parameter management, and execution-mode interfaces as individual layers. Consequently, a complete neural network can be treated as a single computational module and integrated into larger architectures through hierarchical composition.

The constructor of a sequential container typically accepts an ordered collection of layer instances and registers them as child modules. The order of registration determines the order of forward execution and must remain consistent throughout the computational lifecycle. Each registered component should satisfy the standardized module interface, allowing the container to operate without relying on layer-specific implementation details.

Forward propagation through a sequential container is implemented by iterating over its registered layers in their original order. The input tensor is assigned to an intermediate variable, which is repeatedly replaced by the output of each layer\'s forward method. Once every registered layer has completed its computation, the final intermediate representation is returned as the output of the entire container.

Backward propagation follows the opposite execution order because gradients must travel from the final output toward the original input. The sequential container receives an upstream gradient from a loss function or another computational module and passes it through the backward methods of its layers in reverse order. Each layer calculates its local gradients and returns the gradient required by the preceding layer.

This reverse execution mechanism directly reflects the chain rule of differential calculus. Although the complete neural network represents a composition of multiple mathematical functions, the sequential container does not need to calculate the derivative of the entire composition explicitly. Instead, it coordinates individual backward computations, allowing each registered layer to remain responsible for its own mathematical derivative.

The sequential container should not independently reproduce the intermediate caching logic already implemented within individual layers. A linear layer may retain its input tensor, an activation layer may cache its output, and a normalization layer may preserve statistical information. The container primarily manages execution order, while each computational module maintains the information required for its corresponding backward operation.

Parameter management is another essential responsibility of a sequential container. Although the container generally introduces no trainable parameters of its own, it must expose the parameters belonging to all registered child modules. Recursive parameter collection allows an optimizer to access the weights, biases, and normalization parameters of the complete network without manually inspecting every individual layer.

A consistent parameter collection mechanism should preserve references to the original parameter objects rather than returning independent numerical copies. Optimizer updates must modify the parameters actually used during subsequent forward computations. Maintaining object identity also supports gradient accumulation, parameter sharing, checkpoint restoration, and other operations that depend on persistent relationships between computational modules.

The container should also support recursive gradient initialization and clearing through the standardized module interface. Before a new optimization iteration, accumulated gradients may need to be reset to zero according to the selected training policy. Centralizing this operation at the model level eliminates repetitive layer-specific management and reduces the possibility of accidentally retaining gradients from previous training iterations.

Training and evaluation modes must propagate consistently through the sequential container and its registered child modules. Layers such as dropout and batch normalization modify their computational behavior according to the current execution mode. When the container enters evaluation mode, every relevant child module should receive the corresponding state change, ensuring deterministic inference behavior where appropriate.

Persistent state management extends beyond collecting trainable parameters. Batch normalization layers maintain running statistical estimates that are required during inference but are not updated through gradient-based optimization. A sequential container should support recursive collection of both trainable parameters and persistent non-trainable state while preserving the distinction between these categories during serialization and optimization.

Hierarchical naming provides a practical mechanism for identifying parameters and child modules within a sequential architecture. Layers may be assigned numerical indices or explicit descriptive names, producing identifiers such as layers.0.weight or encoder.1.bias. Stable naming conventions improve model inspection, checkpoint management, debugging, and the interpretation of diagnostic information generated during training.

A sequential container can itself be registered as a child module within another sequential container. This nested composition allows developers to construct reusable computational blocks representing feature extraction, classification, regression, or other architectural stages. Recursive execution and parameter management should remain consistent regardless of the number of hierarchical levels present within the complete neural network.

The sequential abstraction also improves the readability of model definitions. A multilayer perceptron can be expressed as an ordered collection of linear layers, nonlinear activation functions, normalization layers, and dropout operations. This declarative representation makes the architectural structure easier to understand while separating the model definition from the procedural details of forward and backward execution.

Shape compatibility between consecutive layers remains an important architectural requirement. The output dimensions produced by one computational module must satisfy the input requirements of the next module. A minimal sequential container may rely on individual layers to validate their inputs, while a more advanced implementation may provide shape inference or preliminary compatibility checks to detect configuration errors before training begins.

The sequential container should provide controlled access to its registered layers for inspection, replacement, and extension. Index-based access allows developers to examine specific computational modules, while iteration supports architectural analysis and debugging. If dynamic modification is supported, changes must preserve child-module registration, parameter discovery, execution modes, and the consistency of any existing optimizer configuration.

Parameter sharing introduces additional considerations when the same layer instance appears multiple times within a sequential container. Shared parameters should not be registered repeatedly with an optimizer, because duplicate updates could modify them more than intended. Furthermore, repeated forward executions of a shared module may require separate computational caches to ensure that each backward operation uses the correct intermediate information.

An empty sequential container can be defined as an identity transformation that returns its input without modification. Under the same convention, backward propagation returns the incoming gradient unchanged. This behavior simplifies dynamic architecture construction and provides a mathematically consistent boundary case. The framework should explicitly document this convention and validate that empty containers behave correctly.

Sequential containers are most appropriate for architectures that can be represented as a single ordered computational chain. More complex structures involving residual connections, parallel branches, multiple inputs, or multiple outputs cannot always be expressed naturally through simple sequential composition. Such architectures generally require custom composite modules or a more flexible computation graph that explicitly represents their dependencies.

Numerical validation should compare the output of a sequential container with the output obtained by manually executing the same layers in the same order. Backward validation should similarly compare input gradients and parameter gradients against independently executed layer operations. Additional tests should examine nested containers, parameter collection, execution-mode propagation, shared modules, and empty-container behavior.

A reliable sequential container establishes an essential architectural foundation for neural networks developed from scratch. By coordinating ordered execution, reverse gradient propagation, recursive parameter discovery, persistent state management, and hierarchical composition, it transforms independent computational layers into reusable models. This abstraction connects low-level layer implementation with complete network construction and prepares the framework for systematic training, evaluation, debugging, and future architectural extensions.

순차 컨테이너(Sequential Container)는 여러 신경망 계층(Neural Network Layer)을 순서가 지정된 실행 파이프라인(Ordered Execution Pipeline)으로 구성하는 모듈형 연산 구조(Modular Computational Structure)이다. 개발자가 모든 계층을 개별적으로 호출하도록 요구하는 대신, 통합 인터페이스(Unified Interface)를 통해 연산 모듈(Computational Module)의 집합을 캡슐화(Encapsulation)한다. 이러한 추상화(Abstraction)는 모델 구축(Model Construction), 순전파(Forward Propagation), 역전파(Backward Propagation), 매개변수 관리(Parameter Management), 재사용 가능한 신경망 아키텍처(Reusable Neural Network Architecture)의 구성을 단순화한다.

순차 컨테이너의 근본적인 동기(Fundamental Motivation)는 아키텍처 구성(Architectural Composition)을 개별 계층의 구현(Implementation)으로부터 분리하는 것이다. 선형 변환(Linear Transformation), 활성화 함수(Activation Function), 드롭아웃(Dropout), 정규화 계층(Normalization Layer)은 각각 자체적인 연산 동작(Computational Behavior)을 정의한다. 순차 컨테이너는 이러한 독립적인 구성 요소의 내부 수학적 연산(Mathematical Operation)에 대한 지식 없이도 이를 완전한 처리 파이프라인(Processing Pipeline)으로 결합한다.

일반적인 순차 아키텍처(Sequential Architecture)에서는 각 계층의 출력(Output)이 바로 다음 계층의 입력(Input)이 된다. 모델이 L개의 연산 계층(Computational Layer)을 포함하는 경우 입력 텐서(Input Tensor) X는 첫 번째 계층을 통과하여 중간 표현(Intermediate Representation)을 생성하고, 이후 나머지 계층에 의해 순차적으로 처리된다. 최종 출력(Final Output)은 순서가 지정된 컬렉션(Ordered Collection) 내부에 정의된 모든 변환의 합성(Composition)을 나타낸다.

순차 컨테이너는 최소 신경망 프레임워크(Minimal Neural Network Framework) 내에서 확립된 기본 모듈 클래스(Base Module Class)를 상속(Inheritance)해야 한다. 이러한 상속을 통해 컨테이너는 개별 계층과 동일한 순전파, 역전파, 매개변수 관리, 실행 모드 인터페이스(Execution-mode Interface)를 제공할 수 있다. 결과적으로 완전한 신경망은 하나의 연산 모듈로 취급될 수 있으며, 계층적 구성(Hierarchical Composition)을 통해 더욱 큰 아키텍처에 통합될 수 있다.

순차 컨테이너의 생성자(Constructor)는 일반적으로 순서가 지정된 계층 인스턴스(Layer Instance)의 컬렉션을 입력받아 이를 하위 모듈(Child Module)로 등록한다. 등록 순서(Registration Order)는 순전파 실행 순서(Forward Execution Order)를 결정하며, 전체 연산 생명주기(Computational Lifecycle)에 걸쳐 일관되게 유지되어야 한다. 등록된 각 구성 요소는 표준화된 모듈 인터페이스(Standardized Module Interface)를 충족해야 하며, 이를 통해 컨테이너는 계층별 구현 세부사항(Layer-specific Implementation Detail)에 의존하지 않고 동작할 수 있다.

순차 컨테이너를 통한 순전파는 등록된 계층을 원래 순서대로 반복 처리(Iteration)함으로써 구현된다. 입력 텐서는 중간 변수(Intermediate Variable)에 할당되며, 해당 변수는 각 계층의 순전파 메서드(Forward Method)가 생성한 출력으로 반복적으로 대체된다. 등록된 모든 계층이 연산을 완료하면 최종 중간 표현(Final Intermediate Representation)이 전체 컨테이너의 출력으로 반환된다.

역전파는 기울기(Gradient)가 최종 출력에서 원래 입력으로 전달되어야 하므로 순전파와 반대되는 실행 순서(Reverse Execution Order)를 따른다. 순차 컨테이너는 손실 함수(Loss Function) 또는 다른 연산 모듈로부터 상류 기울기(Upstream Gradient)를 수신하고, 이를 역순으로 각 계층의 역전파 메서드(Backward Method)에 전달한다. 각 계층은 자체적인 지역 기울기(Local Gradient)를 계산하고 이전 계층에 필요한 기울기를 반환한다.

이러한 역순 실행 메커니즘(Reverse Execution Mechanism)은 미분학(Differential Calculus)의 연쇄 법칙(Chain Rule)을 직접적으로 반영한다. 전체 신경망은 여러 수학적 함수(Mathematical Function)의 합성으로 표현되지만, 순차 컨테이너가 전체 합성 함수(Composite Function)의 미분(Derivative)을 명시적으로 계산할 필요는 없다. 대신 개별 역전파 연산(Backward Computation)을 조정함으로써 등록된 각 계층이 자체적인 수학적 미분(Mathematical Derivative)을 담당하도록 한다.

순차 컨테이너는 개별 계층 내부에 이미 구현된 중간 캐싱 로직(Intermediate Caching Logic)을 독립적으로 중복 구현해서는 안 된다. 선형 계층(Linear Layer)은 입력 텐서를 보존할 수 있으며, 활성화 계층(Activation Layer)은 출력을 캐시에 저장할 수 있고, 정규화 계층은 통계적 정보(Statistical Information)를 보존할 수 있다. 컨테이너는 주로 실행 순서(Execution Order)를 관리하며, 각 연산 모듈은 대응하는 역전파 연산에 필요한 정보를 자체적으로 유지한다.

매개변수 관리(Parameter Management)는 순차 컨테이너의 또 다른 필수적인 책임이다. 컨테이너 자체는 일반적으로 학습 가능한 매개변수(Trainable Parameter)를 도입하지 않지만, 등록된 모든 하위 모듈에 속하는 매개변수를 외부에 제공해야 한다. 재귀적 매개변수 수집(Recursive Parameter Collection)은 최적화기(Optimizer)가 모든 개별 계층을 수동으로 검사하지 않고도 전체 신경망의 가중치(Weight), 편향(Bias), 정규화 매개변수(Normalization Parameter)에 접근할 수 있도록 한다.

일관된 매개변수 수집 메커니즘(Parameter Collection Mechanism)은 독립적인 수치 복사본(Numerical Copy)을 반환하는 대신 원래 매개변수 객체(Parameter Object)에 대한 참조(Reference)를 유지해야 한다. 최적화기의 갱신 연산(Optimizer Update)은 후속 순전파 연산에서 실제로 사용되는 매개변수를 수정해야 한다. 객체 동일성(Object Identity)을 유지하면 기울기 누적(Gradient Accumulation), 매개변수 공유(Parameter Sharing), 체크포인트 복원(Checkpoint Restoration), 연산 모듈 사이의 영속적 관계(Persistent Relationship)에 의존하는 기타 연산도 지원할 수 있다.

컨테이너는 표준화된 모듈 인터페이스를 통해 재귀적 기울기 초기화(Recursive Gradient Initialization)와 기울기 초기화 및 제거(Gradient Clearing)도 지원해야 한다. 새로운 최적화 반복(Optimization Iteration)이 시작되기 전에 선택된 학습 정책(Training Policy)에 따라 누적된 기울기(Accumulated Gradient)를 0으로 재설정해야 할 수 있다. 이러한 연산을 모델 수준(Model Level)에서 중앙집중적으로 관리하면 반복적인 계층별 관리(Layer-specific Management)가 제거되고 이전 학습 반복(Training Iteration)의 기울기를 의도하지 않게 유지할 가능성이 감소한다.

학습 모드(Training Mode)와 평가 모드(Evaluation Mode)는 순차 컨테이너와 등록된 하위 모듈 전체에 일관되게 전파되어야 한다. 드롭아웃과 배치 정규화(Batch Normalization) 같은 계층은 현재 실행 모드(Execution Mode)에 따라 연산 동작을 변경한다. 컨테이너가 평가 모드로 전환되면 관련된 모든 하위 모듈은 대응하는 상태 변경(State Change)을 전달받아야 하며, 이를 통해 필요한 경우 결정론적 추론 동작(Deterministic Inference Behavior)을 보장할 수 있다.

영속적 상태 관리(Persistent State Management)는 학습 가능한 매개변수를 수집하는 것 이상의 범위를 포함한다. 배치 정규화 계층은 추론(Inference) 과정에서 필요하지만 기울기 기반 최적화(Gradient-based Optimization)를 통해 갱신되지 않는 이동 통계 추정값(Running Statistical Estimate)을 유지한다. 순차 컨테이너는 학습 가능한 매개변수와 영속적 비학습 상태(Persistent Non-trainable State)를 모두 재귀적으로 수집할 수 있어야 하며, 직렬화(Serialization)와 최적화(Optimization) 과정에서 이러한 범주 사이의 구분을 유지해야 한다.

계층적 명명(Hierarchical Naming)은 순차 아키텍처 내부의 매개변수와 하위 모듈을 식별하기 위한 실질적인 메커니즘을 제공한다. 계층에는 수치 인덱스(Numerical Index) 또는 명시적인 설명형 이름(Descriptive Name)이 할당될 수 있으며, 이를 통해 \`layers.0.weight\` 또는 \`encoder.1.bias\`와 같은 식별자(Identifier)가 생성된다. 안정적인 명명 규칙(Stable Naming Convention)은 모델 검사(Model Inspection), 체크포인트 관리(Checkpoint Management), 디버깅(Debugging), 학습 과정에서 생성되는 진단 정보(Diagnostic Information)의 해석을 개선한다.

순차 컨테이너 자체는 다른 순차 컨테이너 내부의 하위 모듈로 등록될 수 있다. 이러한 중첩 구성(Nested Composition)은 개발자가 특성 추출(Feature Extraction), 분류(Classification), 회귀(Regression), 기타 아키텍처 단계(Architectural Stage)를 나타내는 재사용 가능한 연산 블록(Reusable Computational Block)을 구축할 수 있도록 한다. 재귀적 실행(Recursive Execution)과 매개변수 관리는 전체 신경망 내부에 존재하는 계층적 수준(Hierarchical Level)의 개수와 관계없이 일관되게 유지되어야 한다.

순차적 추상화(Sequential Abstraction)는 모델 정의(Model Definition)의 가독성(Readability)도 향상시킨다. 다층 퍼셉트론(Multilayer Perceptron, MLP)은 선형 계층, 비선형 활성화 함수(Nonlinear Activation Function), 정규화 계층, 드롭아웃 연산(Dropout Operation)의 순서가 지정된 컬렉션으로 표현할 수 있다. 이러한 선언적 표현(Declarative Representation)은 모델 정의를 순전파 및 역전파 실행의 절차적 세부사항(Procedural Detail)으로부터 분리하면서 아키텍처 구조(Architectural Structure)를 더욱 쉽게 이해할 수 있도록 한다.

연속적인 계층 사이의 형태 호환성(Shape Compatibility)은 중요한 아키텍처 요구사항(Architectural Requirement)으로 유지된다. 하나의 연산 모듈에서 생성된 출력 차원(Output Dimension)은 다음 모듈의 입력 요구사항(Input Requirement)을 충족해야 한다. 최소 순차 컨테이너(Minimal Sequential Container)는 개별 계층이 자체 입력을 검증하도록 할 수 있는 반면, 더욱 발전된 구현은 학습이 시작되기 전에 구성 오류(Configuration Error)를 감지하기 위한 형태 추론(Shape Inference) 또는 사전 호환성 검사(Preliminary Compatibility Check)를 제공할 수 있다.

순차 컨테이너는 검사(Inspection), 교체(Replacement), 확장(Extension)을 위해 등록된 계층에 대한 제어된 접근(Controlled Access)을 제공해야 한다. 인덱스 기반 접근(Index-based Access)은 개발자가 특정 연산 모듈을 검사할 수 있도록 하며, 반복 접근(Iteration)은 아키텍처 분석(Architectural Analysis)과 디버깅을 지원한다. 동적 수정(Dynamic Modification)이 지원되는 경우 변경 사항은 하위 모듈 등록(Child-module Registration), 매개변수 탐색(Parameter Discovery), 실행 모드, 기존 최적화기 구성(Optimizer Configuration)의 일관성을 유지해야 한다.

동일한 계층 인스턴스가 순차 컨테이너 내부에 여러 번 나타나는 경우 매개변수 공유는 추가적인 고려사항을 도입한다. 중복 갱신(Duplicate Update)은 공유 매개변수(Shared Parameter)를 의도한 것보다 더 많이 수정할 수 있으므로 최적화기에 반복적으로 등록되어서는 안 된다. 또한 공유 모듈(Shared Module)의 반복적인 순전파 실행은 각 역전파 연산이 올바른 중간 정보(Intermediate Information)를 사용하도록 보장하기 위해 별도의 연산 캐시(Computational Cache)를 필요로 할 수 있다.

빈 순차 컨테이너(Empty Sequential Container)는 입력을 변경하지 않고 그대로 반환하는 항등 변환(Identity Transformation)으로 정의할 수 있다. 동일한 규약(Convention)에 따라 역전파는 수신된 기울기(Incoming Gradient)를 변경하지 않고 그대로 반환한다. 이러한 동작은 동적 아키텍처 구축(Dynamic Architecture Construction)을 단순화하고 수학적으로 일관된 경계 사례(Boundary Case)를 제공한다. 프레임워크는 이러한 규약을 명시적으로 문서화하고 빈 컨테이너가 올바르게 동작하는지를 검증해야 한다.

순차 컨테이너는 하나의 순서가 지정된 연산 체인(Ordered Computational Chain)으로 표현할 수 있는 아키텍처에 가장 적합하다. 잔차 연결(Residual Connection), 병렬 분기(Parallel Branch), 다중 입력(Multiple Input), 다중 출력(Multiple Output)을 포함하는 더욱 복잡한 구조는 단순한 순차 구성(Sequential Composition)을 통해 항상 자연스럽게 표현할 수 있는 것은 아니다. 이러한 아키텍처는 일반적으로 의존 관계(Dependency)를 명시적으로 표현하는 사용자 정의 복합 모듈(Custom Composite Module) 또는 더욱 유연한 연산 그래프(Computation Graph)를 필요로 한다.

수치적 검증(Numerical Validation)은 순차 컨테이너의 출력을 동일한 계층을 동일한 순서로 수동 실행하여 얻은 출력과 비교해야 한다. 역전파 검증(Backward Validation)도 마찬가지로 입력 기울기(Input Gradient)와 매개변수 기울기(Parameter Gradient)를 독립적으로 실행된 계층 연산의 결과와 비교해야 한다. 추가적인 테스트는 중첩 컨테이너(Nested Container), 매개변수 수집, 실행 모드 전파(Execution-mode Propagation), 공유 모듈, 빈 컨테이너 동작(Empty-container Behavior)을 검사해야 한다.

신뢰성 높은 순차 컨테이너 구현은 처음부터 개발하는 신경망(Neural Network Developed from Scratch)을 위한 필수적인 아키텍처 기반(Architectural Foundation)을 확립한다. 순서가 지정된 실행(Ordered Execution), 역방향 기울기 전파(Reverse Gradient Propagation), 재귀적 매개변수 탐색(Recursive Parameter Discovery), 영속적 상태 관리, 계층적 구성을 조정함으로써 독립적인 연산 계층을 재사용 가능한 모델(Reusable Model)로 변환한다. 이러한 추상화는 저수준 계층 구현(Low-level Layer Implementation)과 완전한 신경망 구축(Complete Network Construction)을 연결하며, 체계적인 학습(Systematic Training), 평가(Evaluation), 디버깅, 향후 아키텍처 확장(Future Architectural Extension)을 위한 프레임워크의 기반을 마련한다.

## 02.09 Custom Layer Design [w/Code]

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

Custom layer design is the process of defining new computational modules that extend the capabilities of a neural network framework beyond its predefined components. A custom layer may introduce a mathematical transformation, a specialized activation function, a normalization mechanism, or a combination of existing operations. Implementing such layers from scratch provides practical insight into the relationship between mathematical definitions and executable neural network components.

The fundamental objective of custom layer design is to preserve architectural flexibility without compromising the consistency of the underlying framework. A well-designed custom layer should integrate naturally with existing linear layers, activation functions, normalization modules, and sequential containers. Its internal computation may differ substantially from other components, but its external behavior should follow the same standardized module interface.

The design process begins by defining the mathematical purpose of the proposed layer. Developers should identify the expected input, the transformation applied to that input, the resulting output, and any trainable parameters involved. A precise mathematical definition establishes the foundation for implementing forward computation, deriving backward gradients, validating numerical behavior, and determining compatibility with surrounding computational modules.

A custom layer should inherit from the base module class established within the minimal neural network framework. This inheritance provides a consistent mechanism for parameter registration, gradient management, execution-mode control, and hierarchical composition. By following the common module interface, developers can introduce new computational behavior without modifying the training loop, optimizer, or sequential execution mechanism.

The constructor of a custom layer should define its configuration values, initialize trainable parameters, and establish any persistent non-trainable state required by the computation. Configuration values may include input dimensions, output dimensions, scaling coefficients, numerical stability constants, or execution options. Temporary information associated with individual forward executions should remain separate from the persistent model definition.

Forward computation defines how the custom layer transforms its input into an output representation. The forward method should implement the intended mathematical operation using vectorized numerical expressions whenever possible. A clear separation between mathematical computation and framework-level responsibilities makes the implementation easier to understand, test, maintain, and extend to alternative computational backends.

Input and output shape management is particularly important when designing reusable custom layers. Developers should explicitly identify the dimensions representing samples, features, channels, sequence positions, or spatial coordinates. Shape validation should detect incompatible inputs before numerical operations produce misleading results. Broadcasting behavior must also be considered carefully to ensure that parameters are applied along the intended dimensions.

Custom layers can be classified according to whether they contain trainable parameters. A parameter-free layer may perform a fixed mathematical transformation, while a parameterized layer introduces values that are adjusted during optimization. Regardless of this distinction, every custom layer should expose a consistent parameter collection interface, returning an empty collection when no trainable parameters are present.

For example, a learnable scaling layer can transform an input tensor X into an output Y using Y = α ⊙ X, where α represents a trainable scaling parameter and ⊙ denotes element-wise multiplication. The scaling parameter may be shared across all input elements or defined independently for each feature. This simple example demonstrates how custom computational behavior can be integrated into a standardized parameter management system.

Backward computation defines how gradients propagate through the custom transformation. Given an upstream gradient representing the derivative of the objective function with respect to the layer output, the backward method must calculate the corresponding input gradient and any required parameter gradients. These derivatives should follow directly from the mathematical definition of the forward operation and the chain rule of differential calculus.

For the learnable scaling layer, the input gradient is calculated by multiplying the upstream gradient by the scaling parameter. The parameter gradient is obtained from the element-wise product of the upstream gradient and the original input, followed by summation across any broadcast dimensions. This example illustrates how parameter sharing and broadcasting influence the reduction operations required during backward propagation.

Intermediate information required by backward computation should be retained during the corresponding forward execution. Depending on the mathematical transformation, this information may include the original input, normalized representations, activation masks, or intermediate numerical values. Developers should retain only the information necessary for gradient computation to avoid unnecessary memory consumption and redundant storage.

A custom layer must distinguish between trainable parameters, persistent non-trainable state, and temporary execution caches. Trainable parameters are modified through gradient-based optimization, while persistent state may be updated according to statistical or operational rules. Temporary caches exist only to support the associated computation and should not normally be included in model checkpoints or optimizer parameter collections.

Some custom layers require different behavior during training and evaluation. A stochastic transformation may generate random masks during training while applying a deterministic operation during inference. A statistical layer may update accumulated estimates only when training is enabled. Such behavior should be controlled through the standardized execution-mode interface rather than independently managed configuration flags.

Numerical stability should be considered throughout the design of both forward and backward operations. Transformations involving exponentials, logarithms, division, square roots, or normalization may encounter overflow, underflow, or undefined numerical values. Stable mathematical formulations and appropriately selected numerical constants should be used to protect computational correctness without unnecessarily altering the intended transformation.

The differentiability of a custom operation must also be examined carefully. Some mathematical functions contain discontinuities or points at which their derivatives are undefined. In such cases, developers may need to establish an explicit gradient convention or select an appropriate subgradient. The chosen behavior should be documented and implemented consistently so that optimization does not depend on ambiguous mathematical assumptions.

Custom layers may also be constructed by composing existing computational modules rather than implementing every operation independently. A composite layer can register linear transformations, activation functions, and normalization components as child modules. This approach promotes code reuse and allows complex computational blocks to inherit the parameter management and execution-mode behavior already established within the framework.

Unlike a simple sequential container, a custom composite layer may define branching structures, residual connections, or multiple computational paths. Its forward method must coordinate the required operations, while its backward method must propagate gradients through the corresponding dependencies. When several computational paths contribute to the same input or parameter, their gradient contributions must be accumulated correctly.

Parameter sharing requires particular attention when a custom layer reuses the same parameter or computational module across multiple operations. Shared parameters must preserve their object identity and receive the combined gradient contributions from every relevant execution path. The framework should avoid duplicate optimizer updates while maintaining sufficient intermediate information for each individual forward and backward computation.

Random number management becomes important when a custom layer incorporates stochastic behavior. Random sampling should follow the framework\'s established reproducibility policy, using appropriately initialized random number generators. During backward computation, any random values that influenced the forward transformation must be reused when required, rather than independently regenerated in a way that changes the derivative.

Numerical gradient checking provides a systematic method for validating custom backward implementations. Small perturbations can be applied to individual input elements or trainable parameters to approximate their derivatives using finite differences. Comparing these numerical approximations with analytical gradients helps identify incorrect derivative expressions, missing gradient contributions, broadcasting errors, and inappropriate reduction operations.

Testing should also examine boundary conditions and representative input configurations. Constant inputs, zero-valued tensors, extreme numerical values, different batch sizes, and multidimensional shapes may reveal problems that remain hidden during ordinary execution. Stochastic layers require controlled random states, while stateful layers require consistent initialization and restoration of persistent information during numerical validation.

Computational efficiency should be evaluated after mathematical correctness has been established. Vectorized operations, efficient broadcasting, minimal intermediate storage, and appropriate numerical data types can substantially improve execution performance. A custom layer should avoid unnecessary tensor copies, repeated calculations, and explicit element-wise iteration when equivalent array-based operations are available within the numerical backend.

Documentation is an essential part of custom layer development because reusable components must communicate their intended behavior clearly. Each layer should describe its mathematical transformation, expected input and output shapes, configuration values, trainable parameters, persistent state, and gradient conventions. Documenting limitations and execution-mode dependencies helps prevent incorrect integration into larger neural network architectures.

A reliable custom layer design establishes the foundation for extending a neural network framework from basic educational components toward specialized computational architectures. By integrating mathematical definitions, standardized interfaces, parameter registration, numerical stability, gradient propagation, and systematic validation, developers can introduce new operations without disrupting existing framework functionality. These principles connect individual layer implementation with advanced computation graphs, extensible model construction, and practical neural network engineering.

사용자 정의 계층 설계(Custom Layer Design)는 신경망 프레임워크(Neural Network Framework)의 기능을 사전에 정의된 구성 요소(Predefined Component)의 범위를 넘어 확장하는 새로운 연산 모듈(Computational Module)을 정의하는 과정이다. 사용자 정의 계층(Custom Layer)은 수학적 변환(Mathematical Transformation), 특수 활성화 함수(Specialized Activation Function), 정규화 메커니즘(Normalization Mechanism), 기존 연산의 조합을 도입할 수 있다. 이러한 계층을 처음부터 구현하는 것(From-scratch Implementation)은 수학적 정의(Mathematical Definition)와 실행 가능한 신경망 구성 요소(Executable Neural Network Component) 사이의 관계에 대한 실질적인 통찰력을 제공한다.

사용자 정의 계층 설계의 근본적인 목적(Fundamental Objective)은 기반 프레임워크(Underlying Framework)의 일관성(Consistency)을 저해하지 않으면서 아키텍처 유연성(Architectural Flexibility)을 유지하는 것이다. 잘 설계된 사용자 정의 계층은 기존 선형 계층(Linear Layer), 활성화 함수(Activation Function), 정규화 모듈(Normalization Module), 순차 컨테이너(Sequential Container)와 자연스럽게 통합되어야 한다. 내부 연산(Internal Computation)은 다른 구성 요소와 상당히 다를 수 있지만, 외부 동작(External Behavior)은 동일한 표준화된 모듈 인터페이스(Standardized Module Interface)를 따라야 한다.

설계 과정(Design Process)은 제안된 계층의 수학적 목적(Mathematical Purpose)을 정의하는 것에서 시작된다. 개발자는 예상 입력(Expected Input), 해당 입력에 적용되는 변환(Transformation), 결과 출력(Resulting Output), 관련된 학습 가능한 매개변수(Trainable Parameter)를 식별해야 한다. 정확한 수학적 정의는 순전파 연산(Forward Computation)의 구현, 역전파 기울기(Backward Gradient)의 도출, 수치적 동작(Numerical Behavior)의 검증, 주변 연산 모듈과의 호환성(Compatibility)을 결정하기 위한 기반을 확립한다.

사용자 정의 계층은 최소 신경망 프레임워크(Minimal Neural Network Framework) 내에서 확립된 기본 모듈 클래스(Base Module Class)를 상속(Inheritance)해야 한다. 이러한 상속은 매개변수 등록(Parameter Registration), 기울기 관리(Gradient Management), 실행 모드 제어(Execution-mode Control), 계층적 구성(Hierarchical Composition)을 위한 일관된 메커니즘을 제공한다. 공통 모듈 인터페이스(Common Module Interface)를 따름으로써 개발자는 학습 루프(Training Loop), 최적화기(Optimizer), 순차 실행 메커니즘(Sequential Execution Mechanism)을 수정하지 않고도 새로운 연산 동작(Computational Behavior)을 도입할 수 있다.

사용자 정의 계층의 생성자(Constructor)는 설정 값(Configuration Value)을 정의하고, 학습 가능한 매개변수를 초기화(Initialization)하며, 연산에 필요한 영속적 비학습 상태(Persistent Non-trainable State)를 확립해야 한다. 설정 값에는 입력 차원(Input Dimension), 출력 차원(Output Dimension), 스케일링 계수(Scaling Coefficient), 수치적 안정성 상수(Numerical Stability Constant), 실행 옵션(Execution Option)이 포함될 수 있다. 개별 순전파 실행(Forward Execution)과 관련된 임시 정보(Temporary Information)는 영속적 모델 정의(Persistent Model Definition)와 분리되어야 한다.

순전파 연산은 사용자 정의 계층이 입력을 출력 표현(Output Representation)으로 변환하는 방식을 정의한다. 순전파 메서드(Forward Method)는 가능한 경우 벡터화된 수치 표현식(Vectorized Numerical Expression)을 사용하여 의도된 수학적 연산(Mathematical Operation)을 구현해야 한다. 수학적 연산과 프레임워크 수준의 책임(Framework-level Responsibility)을 명확하게 분리하면 구현을 더욱 쉽게 이해하고, 테스트하고, 유지보수하며, 대체 연산 백엔드(Alternative Computational Backend)로 확장할 수 있다.

입력 및 출력 형태 관리(Input and Output Shape Management)는 재사용 가능한 사용자 정의 계층을 설계할 때 특히 중요하다. 개발자는 샘플(Sample), 특성(Feature), 채널(Channel), 시퀀스 위치(Sequence Position), 공간 좌표(Spatial Coordinate)를 나타내는 차원을 명시적으로 식별해야 한다. 형태 검증(Shape Validation)은 수치 연산이 잘못된 결과를 생성하기 전에 호환되지 않는 입력(Incompatible Input)을 감지해야 한다. 또한 매개변수가 의도된 차원에 걸쳐 적용되도록 브로드캐스팅 동작(Broadcasting Behavior)을 신중하게 고려해야 한다.

사용자 정의 계층은 학습 가능한 매개변수의 포함 여부에 따라 분류될 수 있다. 매개변수가 없는 계층(Parameter-free Layer)은 고정된 수학적 변환(Fixed Mathematical Transformation)을 수행할 수 있는 반면, 매개변수화된 계층(Parameterized Layer)은 최적화 과정에서 조정되는 값을 도입한다. 이러한 구분과 관계없이 모든 사용자 정의 계층은 일관된 매개변수 수집 인터페이스(Parameter Collection Interface)를 제공해야 하며, 학습 가능한 매개변수가 존재하지 않는 경우 빈 컬렉션(Empty Collection)을 반환해야 한다.

예를 들어, 학습 가능한 스케일링 계층(Learnable Scaling Layer)은 Y = α ⊙ X를 사용하여 입력 텐서(Input Tensor) X를 출력 Y로 변환할 수 있으며, 여기서 α는 학습 가능한 스케일링 매개변수(Trainable Scaling Parameter)를 나타내고 ⊙는 원소별 곱셈(Element-wise Multiplication)을 나타낸다. 스케일링 매개변수는 모든 입력 원소(Input Element)에 걸쳐 공유되거나 각 특성에 대해 독립적으로 정의될 수 있다. 이러한 간단한 예제는 사용자 정의 연산 동작이 표준화된 매개변수 관리 시스템(Standardized Parameter Management System)에 어떻게 통합될 수 있는지를 보여준다.

역전파 연산(Backward Computation)은 사용자 정의 변환(Custom Transformation)을 통해 기울기가 전파되는 방식을 정의한다. 계층 출력에 대한 목적 함수(Objective Function)의 미분(Derivative)을 나타내는 상류 기울기(Upstream Gradient)가 주어지면, 역전파 메서드(Backward Method)는 대응하는 입력 기울기(Input Gradient)와 필요한 매개변수 기울기(Parameter Gradient)를 계산해야 한다. 이러한 미분은 순전파 연산의 수학적 정의와 미분학(Differential Calculus)의 연쇄 법칙(Chain Rule)으로부터 직접 도출되어야 한다.

학습 가능한 스케일링 계층에서 입력 기울기는 상류 기울기에 스케일링 매개변수를 곱하여 계산된다. 매개변수 기울기는 상류 기울기와 원래 입력(Original Input)의 원소별 곱(Element-wise Product)을 계산한 후 브로드캐스팅된 모든 차원(Broadcast Dimension)에 걸쳐 합산함으로써 얻어진다. 이러한 예제는 매개변수 공유(Parameter Sharing)와 브로드캐스팅(Broadcasting)이 역전파 과정에서 필요한 축약 연산(Reduction Operation)에 어떠한 영향을 미치는지를 보여준다.

역전파 연산에 필요한 중간 정보(Intermediate Information)는 대응하는 순전파 실행 과정에서 보존되어야 한다. 수학적 변환에 따라 이러한 정보에는 원래 입력, 정규화된 표현(Normalized Representation), 활성화 마스크(Activation Mask), 중간 수치 값(Intermediate Numerical Value)이 포함될 수 있다. 개발자는 불필요한 메모리 소비(Memory Consumption)와 중복 저장(Redundant Storage)을 방지하기 위해 기울기 계산(Gradient Computation)에 필요한 정보만 보존해야 한다.

사용자 정의 계층은 학습 가능한 매개변수, 영속적 비학습 상태, 임시 실행 캐시(Temporary Execution Cache)를 명확하게 구분해야 한다. 학습 가능한 매개변수는 기울기 기반 최적화(Gradient-based Optimization)를 통해 수정되는 반면, 영속적 상태(Persistent State)는 통계적 규칙(Statistical Rule) 또는 운영 규칙(Operational Rule)에 따라 갱신될 수 있다. 임시 캐시(Temporary Cache)는 관련 연산을 지원하기 위해서만 존재하며, 일반적으로 모델 체크포인트(Model Checkpoint)나 최적화기 매개변수 컬렉션(Optimizer Parameter Collection)에 포함되어서는 안 된다.

일부 사용자 정의 계층은 학습(Training)과 평가(Evaluation) 과정에서 서로 다른 동작을 요구한다. 확률적 변환(Stochastic Transformation)은 학습 과정에서 무작위 마스크(Random Mask)를 생성하는 반면, 추론(Inference) 과정에서는 결정론적 연산(Deterministic Operation)을 적용할 수 있다. 통계적 계층(Statistical Layer)은 학습이 활성화된 경우에만 누적 추정값(Accumulated Estimate)을 갱신할 수 있다. 이러한 동작은 독립적으로 관리되는 설정 플래그(Configuration Flag)가 아니라 표준화된 실행 모드 인터페이스(Standardized Execution-mode Interface)를 통해 제어되어야 한다.

수치적 안정성(Numerical Stability)은 순전파 및 역전파 연산의 전체 설계 과정에서 고려되어야 한다. 지수 함수(Exponential Function), 로그(Logarithm), 나눗셈(Division), 제곱근(Square Root), 정규화(Normalization)를 포함하는 변환에서는 오버플로(Overflow), 언더플로(Underflow), 정의되지 않은 수치 값(Undefined Numerical Value)이 발생할 수 있다. 의도된 변환을 불필요하게 변경하지 않으면서 연산 정확성(Computational Correctness)을 보호하기 위해 안정적인 수학적 공식(Stable Mathematical Formulation)과 적절하게 선택된 수치 상수(Numerical Constant)를 사용해야 한다.

사용자 정의 연산(Custom Operation)의 미분 가능성(Differentiability) 역시 신중하게 검토되어야 한다. 일부 수학적 함수(Mathematical Function)는 불연속점(Discontinuity)이나 미분이 정의되지 않는 지점(Non-differentiable Point)을 포함한다. 이러한 경우 개발자는 명시적인 기울기 규약(Gradient Convention)을 확립하거나 적절한 부분 기울기(Subgradient)를 선택해야 할 수 있다. 최적화가 모호한 수학적 가정(Ambiguous Mathematical Assumption)에 의존하지 않도록 선택된 동작을 문서화(Documentation)하고 일관되게 구현해야 한다.

사용자 정의 계층은 모든 연산을 독립적으로 구현하는 대신 기존 연산 모듈을 조합하여 구축할 수도 있다. 복합 계층(Composite Layer)은 선형 변환, 활성화 함수, 정규화 구성 요소(Normalization Component)를 하위 모듈(Child Module)로 등록할 수 있다. 이러한 접근 방식은 코드 재사용(Code Reuse)을 촉진하며, 복잡한 연산 블록(Computational Block)이 프레임워크 내부에 이미 확립된 매개변수 관리 및 실행 모드 동작(Execution-mode Behavior)을 상속할 수 있도록 한다.

단순한 순차 컨테이너와 달리 사용자 정의 복합 계층(Custom Composite Layer)은 분기 구조(Branching Structure), 잔차 연결(Residual Connection), 다중 연산 경로(Multiple Computational Path)를 정의할 수 있다. 순전파 메서드는 필요한 연산을 조정해야 하며, 역전파 메서드는 대응하는 의존 관계(Dependency)를 통해 기울기를 전파해야 한다. 여러 연산 경로가 동일한 입력 또는 매개변수에 기여하는 경우 각각의 기울기 기여분(Gradient Contribution)은 올바르게 누적되어야 한다.

사용자 정의 계층이 여러 연산에 걸쳐 동일한 매개변수 또는 연산 모듈을 재사용하는 경우 매개변수 공유에 특별한 주의가 필요하다. 공유 매개변수(Shared Parameter)는 객체 동일성(Object Identity)을 유지해야 하며, 관련된 모든 실행 경로(Execution Path)로부터 결합된 기울기 기여분(Combined Gradient Contribution)을 전달받아야 한다. 프레임워크는 개별 순전파 및 역전파 연산에 필요한 충분한 중간 정보를 유지하면서 중복 최적화기 갱신(Duplicate Optimizer Update)을 방지해야 한다.

사용자 정의 계층이 확률적 동작(Stochastic Behavior)을 포함하는 경우 난수 관리(Random Number Management)가 중요해진다. 무작위 샘플링(Random Sampling)은 적절하게 초기화된 난수 생성기(Random Number Generator)를 사용하여 프레임워크에 확립된 재현성 정책(Reproducibility Policy)을 따라야 한다. 역전파 과정에서는 순전파 변환에 영향을 미친 모든 난수 값(Random Value)을 필요한 경우 재사용해야 하며, 미분 결과를 변경하는 방식으로 독립적으로 다시 생성해서는 안 된다.

수치적 기울기 검증(Numerical Gradient Checking)은 사용자 정의 역전파 구현(Custom Backward Implementation)을 검증하기 위한 체계적인 방법(Systematic Method)을 제공한다. 개별 입력 원소 또는 학습 가능한 매개변수에 작은 섭동(Small Perturbation)을 적용하여 유한 차분(Finite Difference)을 통해 미분 값을 근사할 수 있다. 이러한 수치적 근사값(Numerical Approximation)을 해석적 기울기(Analytical Gradient)와 비교하면 잘못된 미분 표현식(Incorrect Derivative Expression), 누락된 기울기 기여분(Missing Gradient Contribution), 브로드캐스팅 오류(Broadcasting Error), 부적절한 축약 연산(Inappropriate Reduction Operation)을 식별하는 데 도움이 된다.

테스트는 경계 조건(Boundary Condition)과 대표적인 입력 구성(Representative Input Configuration)도 검사해야 한다. 상수 입력(Constant Input), 0으로 구성된 텐서(Zero-valued Tensor), 극단적인 수치 값(Extreme Numerical Value), 서로 다른 배치 크기(Batch Size), 다차원 형태(Multidimensional Shape)는 일반적인 실행 과정에서 드러나지 않는 문제를 발견할 수 있도록 한다. 확률적 계층(Stochastic Layer)은 통제된 난수 상태(Controlled Random State)를 필요로 하며, 상태 유지형 계층(Stateful Layer)은 수치적 검증(Numerical Validation) 과정에서 영속적 정보(Persistent Information)의 일관된 초기화와 복원(Restoration)을 요구한다.

연산 효율성(Computational Efficiency)은 수학적 정확성(Mathematical Correctness)이 확립된 이후에 평가되어야 한다. 벡터화된 연산(Vectorized Operation), 효율적인 브로드캐스팅(Efficient Broadcasting), 최소한의 중간 정보 저장(Minimal Intermediate Storage), 적절한 수치 데이터 유형(Numerical Data Type)은 실행 성능(Execution Performance)을 상당히 향상시킬 수 있다. 수치 연산 백엔드(Numerical Backend)에서 동등한 배열 기반 연산(Array-based Operation)을 사용할 수 있는 경우 사용자 정의 계층은 불필요한 텐서 복사(Tensor Copy), 반복 계산(Repeated Calculation), 명시적인 원소별 반복 처리(Element-wise Iteration)를 방지해야 한다.

문서화는 재사용 가능한 구성 요소(Reusable Component)가 의도된 동작(Intended Behavior)을 명확하게 전달해야 하므로 사용자 정의 계층 개발(Custom Layer Development)의 필수적인 부분이다. 각 계층은 자체적인 수학적 변환, 예상 입력 및 출력 형태(Expected Input and Output Shape), 설정 값, 학습 가능한 매개변수, 영속적 상태, 기울기 규약을 설명해야 한다. 제한사항(Limitation)과 실행 모드 의존성(Execution-mode Dependency)을 문서화하면 더욱 큰 신경망 아키텍처(Neural Network Architecture)에 잘못 통합되는 것을 방지하는 데 도움이 된다.

신뢰성 높은 사용자 정의 계층 설계는 신경망 프레임워크를 기본적인 교육용 구성 요소(Basic Educational Component)에서 특수화된 연산 아키텍처(Specialized Computational Architecture)로 확장하기 위한 기반을 확립한다. 수학적 정의, 표준화된 인터페이스(Standardized Interface), 매개변수 등록, 수치적 안정성, 기울기 전파(Gradient Propagation), 체계적인 검증(Systematic Validation)을 통합함으로써 개발자는 기존 프레임워크 기능(Existing Framework Functionality)을 저해하지 않고 새로운 연산을 도입할 수 있다. 이러한 원칙은 개별 계층 구현(Individual Layer Implementation)을 고급 연산 그래프(Advanced Computation Graph), 확장 가능한 모델 구축(Extensible Model Construction), 실용적인 신경망 엔지니어링(Practical Neural Network Engineering)과 연결한다.
