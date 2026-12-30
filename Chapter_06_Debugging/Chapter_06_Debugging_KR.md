**Volume 19. Neural Networks from Scratch**

# 06. Debugging

## 06.00 Why Debugging is Hard

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망 디버깅(Neural Network Debugging)은 신경망이 정상적으로 실행되면서도 의미 있는 학습 동작(Learning Behavior)을 생성하지 못할 수 있다는 점에서 기존 소프트웨어 디버깅(Conventional Software Debugging)과 근본적으로 다르다. 프로그램은 단 하나의 예외(Exception)도 발생시키지 않고 모든 학습 반복(Training Iteration)을 완료하며, 유효한 손실(Loss)을 계산하고 매개변수(Parameter)를 갱신할 수 있다. 그럼에도 불구하고 결과 모델은 데이터에 내재된 관계를 학습하지 못할 수 있다.

신경망을 처음부터 구현(From Scratch Implementation)하는 경우, 개발자가 모든 수학적 연산(Mathematical Operation)과 계산 메커니즘(Computational Mechanism)을 직접 책임져야 하므로 디버깅은 특히 어려워진다. 기존의 딥러닝 프레임워크(Deep Learning Framework)와 달리 NumPy 기반의 최소 구현(Minimal Implementation)은 기울기 검증(Gradient Validation), 수치적 안정성 보호 장치(Numerical Stability Safeguard), 종합적인 진단 도구(Diagnostic Tool)를 자동으로 제공하지 않는다. 이러한 기능은 명시적으로 설계하고 구현해야 한다.

신경망 디버깅의 어려움은 수학적 정확성(Mathematical Correctness), 수치 계산(Numerical Computation), 데이터 품질(Data Quality), 최적화 동역학(Optimization Dynamics) 사이의 상호작용에서 발생한다. 이러한 영역 중 어느 하나에서 발생한 오류도 유사한 관찰 증상(Observable Symptom)을 나타낼 수 있다. 예를 들어, 손실이 감소하지 않는 현상은 잘못된 기울기, 부적절한 초기화(Initialization), 적합하지 않은 학습률(Learning Rate), 잘못 준비된 학습 데이터(Training Data) 등에서 비롯될 수 있다.

기존 소프트웨어는 일반적으로 명시적으로 정의된 규칙을 따르므로 실제 출력(Actual Output)과 기대 결과(Expected Result)를 비교하는 것이 상대적으로 간단하다. 그러나 신경망은 반복적인 최적화(Iterative Optimization)를 통해 동작을 획득한다. 신경망의 중간 표현(Intermediate Representation)과 최종 예측(Final Prediction)은 개별적인 기여도를 해석하기 어려운 수많은 매개변수의 영향을 받는다. 따라서 정확성은 여러 계산 수준(Computational Level)에서 평가되어야 한다.

가장 중요한 문제 중 하나는 무증상 실패(Silent Failure)의 존재이다. 무증상 실패는 구현이 수학적으로 유효한 수치 출력을 생성하지만, 해당 출력이 의도된 계산(Intended Computation)을 나타내지 못하는 경우에 발생한다. 잘못된 행렬 곱셈(Matrix Multiplication), 의도하지 않은 브로드캐스팅(Broadcasting), 부적절한 기울기 누적(Gradient Accumulation), 잘못된 축소 연산(Reduction Operation)은 모두 실행 시간 예외(Runtime Exception)를 발생시키지 않으면서 오류를 유발할 수 있다.

텐서 형상 호환성(Tensor Shape Compatibility)이 반드시 수학적 정확성을 보장하는 것은 아니다. 두 배열(Array)은 NumPy의 브로드캐스팅 규칙(Broadcasting Rule)을 충족하면서도 서로 호환되지 않는 의미적 차원(Semantic Dimension)을 나타낼 수 있다. 예를 들어, 잘못된 형상의 목표 배열(Target Array)은 손실 함수(Loss Function)가 예측값을 의도하지 않은 값과 비교하도록 만들 수 있다. 결과적으로 손실과 기울기는 유한한 값(Finite Value)을 유지하면서 학습 과정이 잘못된 방향으로 지속될 수 있다.

순전파 오류(Forward Propagation Error)는 그 영향이 이후 계층(Layer) 전체에 분산되기 때문에 특히 식별하기 어렵다. 초기 계층에서 발생한 작은 계산 오류(Computational Error)는 신경망 전체의 활성화 분포(Activation Distribution)를 변화시킬 수 있다. 출력 계층(Output Layer)에서 비정상적인 예측이 나타나는 시점에는 문제의 최초 발생 원인(Root Cause)을 즉시 파악하기 어려울 수 있다.

역전파(Backward Propagation)는 기울기가 연쇄 법칙(Chain Rule)의 정확한 적용에 의존하기 때문에 추가적인 복잡성을 유발한다. 모든 계층은 자신의 국소 미분값(Local Derivative)을 계산하고 전달받은 기울기(Incoming Gradient)를 적절하게 전파해야 한다. 누락된 미분 항(Derivative Term), 잘못된 전치 연산(Transpose Operation), 일관되지 않은 기울기 스케일링(Gradient Scaling)은 그럴듯한 수치값을 생성하면서도 최적화가 의도된 목적 함수(Objective Function)에서 벗어나도록 만들 수 있다.

기울기 검사(Gradient Checking)는 구현 오류(Implementation Error)와 최적화 문제(Optimization Problem)를 구분하는 중요한 메커니즘을 제공한다. 해석적으로 계산된 기울기(Analytical Gradient)를 유한 차분법(Finite Difference)을 통해 얻은 수치적 근사값(Numerical Approximation)과 비교함으로써 개발자는 역전파가 기대한 방식으로 동작하는지 평가할 수 있다. 이러한 비교는 개별 계층과 사용자 정의 손실 함수(Custom Loss Function)를 검증할 때 특히 유용하다.

수치적 불안정성(Numerical Instability)은 디버깅을 어렵게 만드는 또 다른 주요 원인이다. 신경망은 유한 정밀도 산술 연산(Finite-Precision Arithmetic)을 사용하여 곱셈(Multiplication), 나눗셈(Division), 지수 연산(Exponentiation), 로그 연산(Logarithmic Operation)을 반복적으로 수행한다. 중간값(Intermediate Value)은 표현 가능한 수치 범위를 초과하거나 유용한 정밀도(Precision)를 유지하기 어려울 정도로 작아질 수 있다. 이러한 조건은 결국 무한대(Infinity), 정의되지 않은 값(Undefined Value), 부정확한 기울기를 생성할 수 있다.

NaN(Not a Number) 또는 Inf(Infinity) 값의 출현은 계산 파이프라인(Computational Pipeline)의 특정 지점에서 수치적 안정성(Numerical Stability)이 이미 저하되었음을 나타내는 경우가 많다. 그러나 유효하지 않은 손실(Invalid Loss)을 탐지하는 것만으로는 반드시 실패를 유발한 연산을 식별할 수 있는 것은 아니다. 효과적인 디버깅을 위해서는 중간 활성화값(Intermediate Activation), 기울기, 매개변수, 최적화 알고리즘 상태(Optimizer State)를 모니터링하여 유효하지 않은 수치값이 최초로 발생한 지점을 식별해야 한다.

기울기 폭발(Exploding Gradient)과 기울기 소실(Vanishing Gradient)은 수학적으로 정확한 구현도 바람직하지 않은 학습 동작을 나타낼 수 있음을 보여준다. 역전파 과정에서 국소 미분값에 대한 반복적인 곱셈은 기울기 크기(Gradient Magnitude)를 급격하게 증가시키거나 감소시킬 수 있다. 기울기 폭발은 불안정한 매개변수 갱신(Parameter Update)을 유발할 수 있으며, 기울기 소실은 초기 계층(Early Layer)이 효과적으로 학습하는 것을 방해할 수 있다.

가중치 초기화(Weight Initialization)는 이러한 기울기 동역학(Gradient Dynamics)에 상당한 영향을 미친다. 지나치게 큰 초기 가중치(Initial Weight)는 극단적인 활성화값을 생성할 수 있으며, 지나치게 작은 가중치는 정보 전파(Information Propagation)를 억제할 수 있다. 또한 뉴런(Neuron) 사이에서 동일한 초기화는 바람직하지 않은 대칭성(Symmetry)을 유지할 수 있다. 결과적으로 초기화 문제는 활성화 함수(Activation Function), 기울기 계산(Gradient Computation), 최적화 알고리즘 구현(Optimizer Implementation)의 오류와 유사한 증상을 나타낼 수 있다.

최적화(Optimization)는 학습 동작이 기울기 크기, 학습률, 매개변수 초기화(Parameter Initialization), 손실 지형의 기하학적 특성(Loss Landscape Geometry) 사이의 관계에 의존하기 때문에 또 다른 불확실성(Uncertainty)을 추가한다. 지나치게 큰 학습률은 진동(Oscillation)이나 발산(Divergence)을 유발할 수 있으며, 지나치게 작은 학습률은 완전한 학습 실패(Training Failure)와 구분하기 어려울 정도로 미세한 변화를 생성할 수 있다.

개별 계층, 손실 함수, 최적화 알고리즘이 정확하게 구현되었더라도 학습 루프(Training Loop) 자체에서 오류가 발생할 수 있다. 잘못된 실행 순서(Execution Order), 누락된 기울기 초기화(Gradient Reset), 반복적인 매개변수 갱신, 학습 모드(Training Mode)와 평가 모드(Evaluation Mode) 사이의 일관되지 않은 전환은 학습 동작을 근본적으로 변화시킬 수 있다. 따라서 디버깅은 개별 함수뿐만 아니라 구성요소 간 상호작용(Component Interaction)도 함께 조사해야 한다.

기울기 누적(Gradient Accumulation)은 특히 미묘한 구현 오류에 취약하다. 일반적인 미니배치 학습(Mini-Batch Training)에서는 다음 독립적인 갱신을 계산하기 전에 기존 기울기를 초기화해야 한다. 기울기 누적이 의도적으로 수행되는 경우에는 기울기 스케일링과 갱신 빈도(Update Frequency)가 의도된 유효 배치 크기(Effective Batch Size)와 일관성을 유지해야 한다. 이를 잘못 처리하면 명시적인 오류 없이 최적화 동역학이 변화할 수 있다.

데이터 관련 문제(Data-Related Problem)는 신경망 내부에서 발생한 것처럼 보이는 증상을 자주 생성한다. 잘못된 레이블(Label), 일관되지 않은 정규화(Normalization), 예상하지 못한 입력 범위(Input Range), 결측값(Missing Value), 정렬이 일치하지 않는 샘플(Misaligned Sample)은 의미 있는 학습을 방해할 수 있다. 실제 문제가 데이터셋 준비 과정(Dataset Preparation Process)에 존재함에도 불구하고 개발자는 모델 아키텍처(Model Architecture)나 최적화 알고리즘(Optimization Algorithm)을 수정하는 데 상당한 시간을 소비할 수 있다.

데이터 누출(Data Leakage)은 겉보기에 매우 우수한 모델 성능(Model Performance)을 생성할 수 있기 때문에 특히 오해하기 쉬운 디버깅 상황을 만든다. 검증 또는 테스트 샘플(Validation or Test Sample)의 정보가 학습에 영향을 미치면 보고된 평가 결과(Evaluation Result)는 더 이상 실제 일반화(Generalization) 성능을 나타내지 못할 수 있다. 이러한 실패를 탐지하려면 데이터셋 경계(Dataset Boundary), 전처리 절차(Preprocessing Procedure), 특징 구성(Feature Construction), 평가 프로토콜(Evaluation Protocol)을 조사해야 한다.

과적합(Overfitting)과 과소적합(Underfitting)은 학습 결과의 해석을 더욱 복잡하게 만든다. 정확하게 구현된 신경망도 낮은 학습 손실(Training Loss)을 달성하면서 학습에 사용되지 않은 데이터(Unseen Data)에서는 낮은 성능을 나타낼 수 있다. 반대로 불충분한 모델 용량(Model Capacity)이나 비효율적인 최적화는 학습 데이터셋과 검증 데이터셋(Validation Dataset) 모두에서 높은 손실을 생성할 수 있다. 이러한 결과는 실제 소프트웨어 결함(Software Defect)과 구분되어야 한다.

무작위성(Randomness)은 신경망 디버깅을 기존 프로그램 디버깅보다 예측하기 어렵게 만든다. 무작위 매개변수 초기화(Random Parameter Initialization), 데이터셋 셔플링(Dataset Shuffling), 미니배치 선택(Mini-Batch Selection), 드롭아웃(Dropout)은 동일한 구현에서도 서로 다른 최적화 궤적(Optimization Trajectory)을 형성할 수 있다. 특정 학습 실행(Training Run)에서 나타난 문제가 다른 실행에서는 발생하지 않을 수 있으므로 체계적인 재현(Systematic Reproduction)은 필수적인 진단 요구사항(Diagnostic Requirement)이 된다.

재현성(Reproducibility)은 난수 시드(Random Seed)를 제어하고, 데이터셋 분할(Dataset Partition)을 보존하며, 구성 매개변수(Configuration Parameter)를 기록하고, 초기 모델 상태(Initial Model State)를 저장함으로써 향상될 수 있다. 그러나 재현성은 수치적 실행 환경(Numerical Execution Environment)과 세부 구현 방식에도 의존한다. 통제된 실험 환경(Controlled Experimental Environment)은 관찰된 차이가 의도적인 수정(Deliberate Modification)에서 발생한 것인지, 통제되지 않은 변동성(Uncontrolled Variability)에서 발생한 것인지 판단할 수 있도록 한다.

또 다른 중요한 어려움은 오류의 지연된 발현(Delayed Manifestation of Error)이다. 잘못된 연산은 첫 번째 학습 반복에서 매우 작은 수치적 불일치(Numerical Discrepancy)만을 생성할 수 있다. 최적화가 지속되면서 반복적인 매개변수 갱신은 이러한 불일치를 증폭시켜 결국 신경망을 불안정하게 만들 수 있다. 따라서 최종 실패(Final Failure)만을 대상으로 디버깅을 수행하면 해당 실패를 유발한 초기 계산 조건(Initial Computational Condition)을 간과할 수 있다.

내부 활성화 분포(Internal Activation Distribution)를 모니터링하는 것은 이러한 숨겨진 과정에 대한 유용한 정보를 제공한다. 활성화 통계(Activation Statistics)는 포화된 뉴런(Saturated Neuron), 비활성 ReLU 유닛(Inactive ReLU Unit), 과도한 출력 크기(Output Magnitude), 점진적으로 축소되는 표현(Shrinking Representation)을 드러낼 수 있다. 여러 계층에 걸쳐 이러한 특성을 조사하면 개발자는 순방향 계산 경로(Forward Computational Pathway) 전체에서 정보가 효과적으로 전달되고 있는지 이해할 수 있다.

기울기 시각화(Gradient Visualization)는 학습 신호(Learning Signal)가 신경망 전체에서 어떻게 전파되는지를 보여줌으로써 활성화 분석(Activation Analysis)을 보완한다. 계층별 기울기 노름(Layer-Wise Gradient Norm), 값의 분포(Value Distribution), 매개변수 갱신 크기(Parameter Update Magnitude)는 집계된 손실 측정값(Aggregate Loss Measurement)에서는 확인할 수 없는 비정상적인 동작을 드러낼 수 있다. 이러한 관찰은 불균형하게 크거나 작은 최적화 신호(Optimization Signal)를 전달받는 계층을 식별하는 데 특히 유용하다.

신뢰할 수 있는 디버깅 전략(Debugging Strategy)은 계산 복잡성(Computational Complexity)을 줄이는 것에서 시작한다. 전체 데이터셋을 사용하여 대규모 신경망을 즉시 학습시키는 대신, 개발자는 작고 결정론적인 입력(Deterministic Input), 단순화된 아키텍처(Simplified Architecture), 수동으로 검증할 수 있는 매개변수값(Manually Verifiable Parameter Value)을 사용할 수 있다. 이러한 접근법은 기대 출력을 더욱 쉽게 계산할 수 있도록 하며, 조사해야 하는 상호작용 변수(Interacting Variable)의 수를 감소시킨다.

매우 작은 데이터셋에 의도적으로 과적합시키는 능력은 또 다른 유용한 진단 기법(Diagnostic Technique)을 제공한다. 규제(Regularization)가 비활성화되어 있고 모델이 충분한 용량을 갖추고 있다면, 일반적으로 소규모 학습 예제(Training Example)의 집합을 학습할 수 있어야 한다. 이러한 통제된 조건(Controlled Condition)에서 학습에 실패한다면 잘못된 기울기, 부적절한 최적화 설정(Optimization Setting), 데이터 불일치(Data Inconsistency), 구현 결함(Implementation Defect)이 존재할 가능성을 나타낼 수 있다.

궁극적으로 신경망 디버깅은 소프트웨어 공학(Software Engineering), 수학적 검증(Mathematical Verification), 수치 해석(Numerical Analysis), 실험적 추론(Experimental Reasoning)의 결합을 요구한다. 신경망 프레임워크(Neural Network Framework)를 처음부터 구축하는 것은 이러한 관계를 직접 관찰할 수 있도록 한다. 개발자는 수치적 실패(Numerical Failure), 기울기 동작(Gradient Behavior), 초기화, 데이터 품질, 일반화, 내부 표현(Internal Representation)에 대한 체계적인 조사를 통해 신뢰할 수 있는 신경망 공학(Neural Network Engineering)의 기반을 확립할 수 있다.

## 06.01 NaN and Inf Detection [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

수치적 안정성(Numerical Stability)은 신경망을 처음부터 구현(From Scratch Implementation)하기 위한 기본적인 요구사항이다. 이는 학습의 모든 단계가 수치값(Numerical Value)의 신뢰할 수 있는 표현과 변환에 의존하기 때문이다. 중간 계산(Intermediate Computation)에서 NaN(Not a Number) 또는 Inf(Infinity)가 발생하면 순전파(Forward Propagation), 역전파(Backward Propagation), 매개변수 갱신(Parameter Update)의 무결성(Integrity)이 급격하게 저하될 수 있다. 따라서 이러한 값을 탐지하는 것은 신경망 디버깅(Neural Network Debugging)의 필수적인 구성요소이다.

NaN(Not a Number)은 부동소수점 산술 연산(Floating-Point Arithmetic)에서 정의되지 않거나 표현할 수 없는 수치 결과를 나타낸다. 일반적으로 0을 0으로 나누거나, 무한대에서 무한대를 빼거나, 음의 실수에 대한 제곱근(Square Root)을 계산하는 것처럼 의미 있는 수치적 해석이 불가능한 연산에서 발생한다. NaN이 계산 파이프라인(Computational Pipeline)에 유입되면 이후의 산술 연산(Arithmetic Operation)을 통해 신경망 전체로 전파되는 경우가 많다.

Inf(Infinity)는 양의 무한대(Positive Infinity) 또는 음의 무한대(Negative Infinity)를 나타내며, 일반적으로 수치 계산 결과가 부동소수점 데이터 유형(Floating-Point Data Type)의 표현 가능 범위를 초과하거나 0이 아닌 유한값(Finite Value)을 0으로 나눌 때 발생한다. NaN과 달리 무한대는 특정한 수학적 의미를 갖는 연산에 참여할 수 있다. 그러나 신경망의 매개변수(Parameter), 활성화값(Activation), 기울기(Gradient)에서 예상하지 못한 무한대가 나타나는 것은 일반적으로 심각한 수치적 문제가 존재할 가능성을 나타낸다.

IEEE 754 부동소수점 표준(IEEE 754 Floating-Point Standard)은 일반적으로 사용되는 수치 데이터 유형(Numerical Data Type)에서 NaN과 무한대의 표현 및 동작 방식을 정의한다. NumPy는 이러한 규약을 따르므로 유효하지 않은 수치 연산(Invalid Numerical Operation)이 실행을 즉시 종료시키는 대신 특수한 부동소수점 값(Special Floating-Point Value)을 생성할 수 있다. 결과적으로 신경망 구현은 내부 수치 상태(Internal Numerical State)가 손상된 이후에도 학습을 계속 수행할 수 있다.

부동소수점 오버플로(Floating-Point Overflow)는 계산된 값의 크기가 해당 데이터 유형의 최대 표현 가능 값(Maximum Representable Value)을 초과할 때 발생한다. 지수 함수(Exponential Function)는 입력값이 증가함에 따라 출력값이 급격하게 증가하므로 이러한 문제에 특히 취약하다. 예를 들어, 소프트맥스(Softmax) 계산 과정에서 매우 큰 양의 로짓(Logit)에 지수 함수를 직접 적용하면 무한대가 생성되고, 이후 유효하지 않은 확률값(Invalid Probability Value)이 발생할 수 있다.

부동소수점 언더플로(Floating-Point Underflow)는 수치값이 정확하게 표현하기 어려울 정도로 작아질 때 발생한다. 언더플로가 반드시 NaN이나 Inf를 직접 생성하는 것은 아니지만, 중간값(Intermediate Value)을 0으로 감소시키거나 수치적 정밀도(Numerical Precision)를 크게 저하시킬 수 있다. 이후 나눗셈(Division)이나 로그 연산(Logarithmic Operation)이 수행되면 유효하지 않은 결과가 생성될 수 있으므로 언더플로는 수치적 불안정성(Numerical Instability)을 유발하는 중요한 간접적 요인이 된다.

활성화 함수(Activation Function)는 부동소수점의 한계(Floating-Point Limitation)를 고려하지 않고 수학적 표현식을 구현할 경우 수치적 불안정성을 유발할 수 있다. 시그모이드(Sigmoid)를 직접 구현하면 지나치게 큰 양의 인수(Argument)를 사용하여 지수 함수를 계산할 수 있다. 마찬가지로 불안정한 소프트맥스 구현(Unstable Softmax Implementation)은 무한대의 지수값(Exponential Value)을 생성하여 확률 정규화(Probability Normalization) 과정에서 정의되지 않은 나눗셈을 발생시킬 수 있다.

수치적으로 안정적인 공식(Numerically Stable Formulation)은 의도된 결과를 변경하지 않으면서 수학적 표현식(Mathematical Expression)을 변환하여 이러한 위험을 감소시킨다. 소프트맥스는 지수 연산(Exponentiation)을 수행하기 전에 최댓값에 해당하는 로짓(Maximum Logit)을 빼는 방식으로 안정화할 수 있으며, 시그모이드는 양의 입력과 음의 입력에 대해 서로 다른 계산 표현식(Computational Expression)을 사용할 수 있다. 이러한 기법은 수학적 동등성(Mathematical Equivalence)을 유지하면서 순전파 과정에서 오버플로가 발생할 가능성을 감소시킨다.

손실 함수(Loss Function)는 유효하지 않은 수치값이 발생하는 또 다른 일반적인 원인이다. 교차 엔트로피(Cross-Entropy) 계산에는 로그 연산이 포함되며, 예측 확률(Predicted Probability)이 0에 도달하면 문제가 발생한다. 0에 대한 로그를 직접 계산하면 음의 무한대가 생성되며, 이후 0과의 곱셈(Multiplication)은 NaN을 생성할 수 있다. 수치적으로 안정적인 로그 합 지수 공식(Log-Sum-Exp Formulation)을 통해 소프트맥스와 교차 엔트로피를 결합하면 이러한 수치적 실패(Numerical Failure)를 예방하는 데 도움이 된다.

평균 제곱 오차(Mean Squared Error, MSE) 역시 예측 오차(Prediction Error)가 지나치게 커질 경우 수치적으로 불안정해질 수 있다. 큰 잔차(Residual)를 제곱하면 그 크기가 더욱 증가하여 표현 가능한 수치 범위(Numerical Range)를 초과할 수 있다. 평균 제곱 오차는 수학적으로 단순해 보이지만, 불안정한 매개변수 갱신이나 부적절하게 스케일링된 입력 데이터(Improperly Scaled Input Data)는 일반적인 회귀 목적 함수(Regression Objective)를 심각한 수치적 오버플로의 원인으로 변화시킬 수 있다.

역전파는 반복적인 곱셈과 누적(Accumulation)을 통해 기울기를 계산하므로 수치적 문제를 증폭시키는 경우가 많다. 큰 활성화값, 불안정한 국소 미분값(Local Derivative), 부적절한 기울기 스케일링(Gradient Scaling)은 지나치게 큰 기울기를 생성할 수 있다. 이러한 기울기가 매개변수 갱신에 사용되면 이후의 순전파에서 더욱 극단적인 값이 생성될 수 있으며, 결과적으로 파괴적인 피드백 순환(Destructive Feedback Cycle)이 형성된다.

최적화 알고리즘 구현(Optimizer Implementation)은 내부 상태(Internal State)가 모델 매개변수(Model Parameter)와 독립적으로 유효하지 않게 될 수 있으므로 특별한 주의가 필요하다. 모멘텀(Momentum), RMSProp, Adam과 같은 알고리즘은 누적 기울기 통계(Accumulated Gradient Statistics) 또는 이동 평균(Moving Average)을 유지한다. 기울기 제곱 계산(Squared Gradient Computation), 잘못된 분모 처리(Denominator Handling), 불안정한 학습률(Learning Rate)은 이러한 상태를 손상시켜 이전 순전파가 정상적으로 보이는 경우에도 유효하지 않은 매개변수 갱신을 유발할 수 있다.

최적화 및 정규화 알고리즘(Normalization Algorithm)에서 사용되는 엡실론 상수(Epsilon Constant)는 0으로 나누는 연산과 지나치게 작은 분모에 대한 수치적 보호 장치(Numerical Safeguard)를 제공한다. 그러나 엡실론을 추가하는 것만으로 전체적인 수치적 안정성이 보장되는 것은 아니다. 부적절한 사용은 최적화 동작(Optimization Behavior)을 변화시키거나 근본적인 구현 오류(Implementation Error)를 은폐할 수 있으므로 엡실론의 적용 위치와 크기는 수학적 공식과 일관성을 유지해야 한다.

NumPy 기반 신경망 프레임워크(NumPy-Based Neural Network Framework)에서는 내장 함수(Built-in Function)인 isnan, isinf, isfinite를 사용하여 수치적 이상 탐지(Numerical Detection)를 구현할 수 있다. isnan 함수는 정의되지 않은 수치값을 식별하며, isinf 함수는 양의 무한대와 음의 무한대를 탐지한다. isfinite 함수는 배열 요소(Array Element)가 이후 계산에 적합한 일반적인 유한 수치값(Finite Numerical Value)을 포함하고 있는지 판단하기 위한 통합 메커니즘(Unified Mechanism)을 제공한다.

재사용 가능한 수치 검증 함수(Reusable Numerical Validation Function)는 배열(Array)과 함께 해당 배열의 계산상 발생 위치를 식별할 수 있는 문맥 정보(Contextual Information)를 입력받아야 한다. 단순히 불리언 값(Boolean Value)만 반환하는 대신 텐서 이름(Tensor Name), 형상(Shape), 데이터 유형(Data Type), 유효하지 않은 요소의 개수(Number of Invalid Elements), 해당 요소의 위치(Position)를 보고할 수 있다. 이러한 진단 정보(Diagnostic Information)를 활용하면 개발자는 모든 중간 배열(Intermediate Array)을 수동으로 검사하지 않고도 문제가 발생한 연산을 식별할 수 있다.

수치 검증(Numerical Validation)은 순전파 과정의 적절한 계산 경계(Computational Boundary)에 통합되어야 한다. 입력 텐서(Input Tensor), 선형 변환(Linear Transformation), 활성화 출력(Activation Output), 정규화 결과(Normalization Result), 최종 예측(Final Prediction)은 유용한 검사 지점(Inspection Point)이 된다. 이러한 중간값을 검사하면 최종 손실이 유효하지 않게 된 이후에야 손상을 발견하는 대신, 최초로 관찰된 수치적 실패 지점을 식별할 수 있다.

역전파에서도 입력 기울기(Incoming Gradient), 국소 미분값, 매개변수 기울기(Parameter Gradient), 출력 기울기(Outgoing Gradient)에 대한 동일한 검사 메커니즘(Inspection Mechanism)이 필요하다. 연속된 계층(Layer) 사이의 수치적 유효성(Numerical Validity)을 비교하면 유효하지 않은 값이 특정 역전파 연산(Backward Operation) 내부에서 발생했는지, 아니면 이후 계층으로부터 전달되었는지 판단할 수 있다. 이러한 구분은 수치적 불안정성의 실제 계산상 원인(Computational Source)을 식별하는 데 필수적이다.

매개변수 검증(Parameter Validation)은 최적화 알고리즘의 갱신 전후에 수행되어야 한다. 이러한 연산은 기울기 계산(Gradient Computation)과 다음 학습 반복(Training Iteration)을 연결하기 때문이다. 갱신 전후의 매개변수를 검사하면 개발자는 기존의 수치적 손상(Numerical Corruption)과 새롭게 발생한 수치적 오류(Numerical Error)를 구분할 수 있다. 유효하지 않은 모멘텀이나 분산 추정값(Variance Estimate)이 여러 학습 반복에 걸쳐 지속될 수 있으므로 최적화 알고리즘 상태(Optimizer State)도 함께 검사해야 한다.

학습 루프(Training Loop)는 프레임워크 전체의 수치적 이상 탐지를 조정하는 중심적인 위치를 제공한다. 견고한 디버깅 구성(Robust Debugging Configuration)은 각 반복 과정에서 입력 배치(Input Batch), 예측값(Prediction), 손실값(Loss Value), 기울기, 최적화 알고리즘 상태, 갱신된 매개변수(Updated Parameter)를 검증할 수 있다. 유효하지 않은 값이 탐지되면 추가 계산이 실패 원인 진단에 필요한 증거를 덮어쓰기 전에 일반적으로 학습을 중단해야 한다.

NumPy는 seterr와 errstate를 통해 구성 가능한 부동소수점 오류 처리(Floating-Point Error Handling) 기능도 제공한다. 이러한 메커니즘은 0으로 나누기(Division by Zero), 오버플로, 언더플로, 유효하지 않은 산술 연산(Invalid Arithmetic)이 발생할 때 경고(Warning) 또는 예외(Exception)를 생성하도록 설정할 수 있다. 디버깅 과정에서 선택된 수치적 조건에 대해 예외를 발생시키면 이후 계산에서 나타나는 결과만 검사하는 것보다 문제가 발생한 연산을 더욱 정확하게 식별할 수 있다.

예외 기반 탐지(Exception-Based Detection)는 명시적인 수치 검증(Explicit Numerical Validation)을 대체하는 것이 아니라 보완해야 한다. 부동소수점 오류 설정(Floating-Point Error Setting)은 입력 배열(Input Array)에 이미 존재하는 유효하지 않은 값이나 새로운 산술 연산 경고를 발생시키지 않고 전파되는 값을 식별하지 못할 수 있다. 연산 수준의 오류 처리(Operation-Level Error Handling)와 텐서 수준의 검사(Tensor-Level Inspection)를 결합하면 계산 파이프라인 전반에서 더욱 광범위한 진단 범위(Diagnostic Coverage)를 확보할 수 있다.

진단 로깅(Diagnostic Logging)은 여러 차례의 성공적인 학습 반복 이후에 발생하는 수치적 실패를 조사하는 데 필수적이다. 관련 정보에는 에포크(Epoch), 배치 인덱스(Batch Index), 계층 식별자(Layer Identifier), 연산 이름(Operation Name), 학습률, 활성화 범위(Activation Range), 기울기 노름(Gradient Norm), 매개변수 통계(Parameter Statistics)가 포함된다. 이러한 조건을 기록하면 수치적 실패가 관찰되기 이전에 불안정성이 어떻게 진행되었는지 판단하기 위한 이력 정보(Historical Context)를 확보할 수 있다.

수치 모니터링(Numerical Monitoring)은 위험한 크기에 접근하는 유한값도 함께 조사해야 한다. 텐서(Tensor)에 NaN이나 Inf가 포함되어 있지 않더라도 비정상적으로 큰 활성화값이나 기울기가 나타날 수 있다. 최솟값(Minimum Value), 최댓값(Maximum Value), 절댓값의 크기(Absolute Magnitude), 분포 통계(Distribution Statistics)를 추적하면 부동소수점의 표현 한계를 초과하여 되돌릴 수 없는 수치적 손상이 발생하기 전에 불안정성에 대한 조기 경고(Early Warning)를 제공할 수 있다.

유효하지 않은 수치값이 신경망 외부에서 발생할 수도 있으므로 입력 데이터 검증(Input Data Validation) 역시 중요하다. 누락된 측정값(Missing Measurement), 손상된 데이터셋(Corrupted Dataset), 부적절한 정규화, 전처리(Preprocessing) 과정에서의 0으로 나누기는 학습 샘플(Training Sample)에 NaN이나 Inf를 유입시킬 수 있다. 배치 구성(Batching) 이전에 이러한 조건을 탐지하면 외부 데이터 문제(External Data Problem)가 신경망 아키텍처(Neural Network Architecture)나 최적화 알고리즘의 문제로 잘못 해석되는 것을 방지할 수 있다.

서로 다른 부동소수점 데이터 유형은 각기 다른 수치 범위와 정밀도 수준(Precision Level)을 제공한다. float64를 사용할 때 안정적으로 수행되는 계산도 float32 또는 float16을 사용하면 오버플로가 발생할 수 있다. 따라서 개발자는 수치적 실패를 조사할 때 데이터 유형 선택(Data Type Selection)을 고려해야 한다. 동시에 수치적 정밀도를 높이는 것만으로 불안정한 수학적 공식(Unstable Mathematical Formulation)이나 부적절한 학습 구성(Training Configuration)이 자동으로 수정되는 것은 아니라는 점을 인식해야 한다.

NaN이나 Inf를 유한값으로 자동 대체(Automatic Replacement)하는 방식은 일반적으로 주요 디버깅 전략(Debugging Strategy)으로 적합하지 않다. 이러한 대체 연산(Replacement Operation)은 학습을 지속할 수 있도록 하지만, 수학적 결함(Mathematical Defect)을 은폐하고 신뢰할 수 없는 기울기(Unreliable Gradient)나 손상된 매개변수 상태(Corrupted Parameter State)를 생성할 수 있다. 수치값 대체(Numerical Replacement)는 해당 응용 분야(Application Domain)와 근본적인 계산 설계(Computational Design)에 의해 그 의미가 명확하게 정당화되는 경우에만 도입해야 한다.

수치적 실패를 재현(Reproduction)하려면 해당 실패가 발생한 조건을 보존해야 한다. 문제가 발생한 입력 배치, 난수 시드(Random Seed), 모델 매개변수, 최적화 알고리즘 상태, 학습 구성을 저장하면 개발자는 실패한 계산을 재구성(Reconstruction)할 수 있다. 재현 가능한 실패(Reproducible Failure)는 더욱 작은 계산 예제(Computational Example), 상세한 중간값 검사(Intermediate Inspection), 개별 연산에 대한 통제된 수정(Controlled Modification)을 통해 조사할 수 있다.

포괄적인 수치적 이상 탐지(Comprehensive Numerical Detection)는 모든 텐서를 검사하기 위해 추가적인 배열 연산(Array Operation)이 필요하므로 계산 오버헤드(Computational Overhead)를 발생시킨다. 따라서 실용적인 프레임워크는 구성 가능한 디버깅 수준(Configurable Debugging Level)을 제공하여 개발 단계에서는 집중적인 검증(Intensive Validation)을 수행하고, 일반적인 학습 과정에서는 더욱 선택적인 모니터링(Selective Monitoring)을 수행할 수 있도록 해야 한다. 새로운 계층, 손실 함수, 최적화 알고리즘, 수치 데이터 유형이 도입될 때마다 핵심적인 검사 기능(Critical Check)을 사용할 수 있어야 한다.

궁극적으로 NaN 및 Inf 탐지(NaN and Inf Detection)는 독립적인 오류 검사 연산(Error-Checking Operation)이 아니라 통합된 신뢰성 메커니즘(Integrated Reliability Mechanism)으로 다루어져야 한다. 수치적으로 안정적인 수학적 공식, 명시적인 수치 검증, 부동소수점 예외 처리(Floating-Point Exception Handling), 진단 로깅, 재현 가능한 실패 분석(Reproducible Failure Analysis)을 결합함으로써 개발자는 수치적 불안정성의 근본적인 발생 원인을 식별하고 신경망을 처음부터 구현하여 학습시키기 위한 신뢰할 수 있는 기반(Reliable Foundation)을 확립할 수 있다.

## 06.02 Gradient Exploding Vanishing

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

기울기 폭발(Exploding Gradient)과 기울기 소실(Vanishing Gradient)은 신경망 학습(Neural Network Training)에서 발생하는 두 가지 근본적인 문제이며, 특히 신경망이 여러 계산 계층(Computational Layer)을 포함할 때 두드러진다. 두 현상은 모두 역전파(Backward Propagation) 과정에서 연쇄 법칙(Chain Rule)이 반복적으로 적용되면서 발생한다. 기울기가 지나치게 커지거나 점진적으로 작아지면 최적화 과정(Optimization Process)은 신경망의 매개변수(Parameter)를 안정적이고 효과적으로 갱신하는 능력을 상실한다.

신경망을 처음부터 구현(From Scratch Implementation)하는 경우, 개발자가 각 계층을 통과하는 미분값(Derivative)을 명시적으로 계산하고 전파해야 하므로 기울기 동작(Gradient Behavior)을 이해하는 것이 특히 중요하다. 기존의 딥러닝 프레임워크(Deep Learning Framework)와 달리 NumPy 기반의 최소 구현(Minimal Implementation)은 종합적인 기울기 모니터링(Gradient Monitoring)이나 보호 메커니즘(Protective Mechanism)을 자동으로 제공하지 않는다. 따라서 개발자는 비정상적인 기울기 동작을 식별하고 적절한 교정 전략(Corrective Strategy)을 구현해야 한다.

역전파는 계산 그래프(Computational Graph) 전체의 국소 미분값(Local Derivative)을 결합하여 각각의 학습 가능한 매개변수(Trainable Parameter)에 대한 손실 함수(Loss Function)의 미분값을 계산한다. 다층 신경망(Multilayer Neural Network)에서 초기 계층에 도달하는 기울기는 가중치 행렬(Weight Matrix)과 활성화 함수의 미분값(Activation Derivative)을 연속적으로 곱한 결과에 의존한다. 이러한 곱의 크기는 학습 신호(Learning Signal)가 신경망을 역방향으로 통과하는 동안 충분한 정보를 유지할 수 있는지를 결정한다.

기울기 소실 문제(Vanishing Gradient Problem)는 역전파 과정에서 기울기 크기(Gradient Magnitude)가 점진적으로 감소할 때 발생한다. 연속적인 변환(Transformation)이 입력 기울기(Incoming Gradient)의 크기를 반복적으로 감소시키면 초기 계층(Early Layer)의 매개변수는 극도로 작은 최적화 신호(Optimization Signal)를 전달받는다. 신경망은 유효한 수치 출력(Numerical Output)을 계속 계산할 수 있지만, 이러한 매개변수의 변화량은 무시할 수 있을 정도로 작아져 유용한 중간 표현(Intermediate Representation)을 효과적으로 학습하지 못하게 된다.

기울기 폭발 문제(Exploding Gradient Problem)는 반대되는 상황으로, 역전파 과정에서 기울기 크기가 지나치게 증가하는 현상을 나타낸다. 입력 기울기를 증폭시키는 변환을 반복적으로 곱하면 극도로 큰 매개변수 미분값(Parameter Derivative)이 생성될 수 있다. 이러한 기울기가 최적화 알고리즘(Optimizer)에 사용되면 매개변수 갱신(Parameter Update)이 불균형하게 커져 불안정한 학습 동작(Unstable Learning Behavior), 진동하는 손실값(Oscillating Loss Value), 수치적 발산(Numerical Divergence)을 유발할 수 있다.

신경망의 깊이(Network Depth)는 두 가지 문제에 대한 취약성(Susceptibility)에 상당한 영향을 미친다. 개별 계층에서 발생하는 비교적 작은 증폭(Amplification)이나 감쇠(Attenuation)도 심층 아키텍처(Deep Architecture) 전체에 걸쳐 누적되면 상당한 차이를 만들어낼 수 있다. 결과적으로 두세 개의 계층으로 성공적으로 학습되는 신경망도 초기화(Initialization), 활성화 함수(Activation Function), 아키텍처 설계(Architectural Design)를 재검토하지 않고 계층을 추가하면 심각한 기울기 불안정성(Gradient Instability)을 나타낼 수 있다.

활성화 함수는 기울기 전파 특성(Gradient Propagation Characteristic)을 결정하는 데 핵심적인 역할을 한다. 시그모이드 함수(Sigmoid Function)의 최대 미분값(Maximum Derivative)은 0.25이며, 입력값이 포화 영역(Saturated Region)에 진입하면 미분값은 0에 가까워진다. 이러한 작은 미분값을 반복적으로 곱하면 학습 신호가 상당히 약화될 수 있으며, 특히 여러 연속적인 계층에 시그모이드 활성화(Sigmoid Activation)가 적용되는 심층 신경망(Deep Neural Network)에서 이러한 현상이 두드러진다.

쌍곡 탄젠트 함수(Hyperbolic Tangent Function)는 0 중심의 활성화 출력(Zero-Centered Activation Output)을 제공하며 최대 미분값은 1이다. 그러나 입력값의 크기가 지나치게 커지면 미분값 역시 0에 가까워진다. 특정 조건에서 tanh는 시그모이드보다 유리한 특성을 제공할 수 있지만, 신경망 전체에서 활성화 분포(Activation Distribution)가 적절하게 제어되지 않으면 여전히 포화(Saturation)와 기울기 소실에 취약하다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 양의 입력값에 대한 미분값이 1이므로 일부 기울기 감쇠 문제(Gradient Attenuation Problem)를 완화한다. 그러나 음의 입력값에 대한 미분값은 0이므로 활성화 함수를 통해 기울기를 전달받지 못하는 비활성 뉴런(Inactive Neuron)이 생성될 수 있다. 일반적으로 죽은 ReLU 문제(Dying ReLU Problem)라고 알려진 이러한 상태는 영향을 받은 뉴런이 이후의 학습 과정에 의미 있게 기여하는 것을 방해할 수 있다.

가중치 행렬은 입력 벡터(Incoming Vector)를 증폭하거나 감쇠시키는 특성을 통해 기울기 전파에 영향을 미친다. 이러한 행렬의 특이값(Singular Value)은 활성화 함수의 미분값과 함께 여러 계층을 통과하는 기울기의 크기가 어떻게 변화하는지를 결정한다. 변환 크기(Transformation Magnitude)의 적절한 분포를 유지하면 반복적인 역방향 계산(Backward Computation) 과정에서 학습 신호가 체계적으로 확대되거나 축소되는 현상을 방지하는 데 도움이 된다.

따라서 가중치 초기화(Weight Initialization)는 기울기 안정성(Gradient Stability)과 밀접하게 연결되어 있다. 지나치게 큰 값으로 가중치를 초기화하면 큰 활성화값(Activation Value)과 불안정한 기울기가 생성될 수 있으며, 지나치게 작은 가중치는 정보 전파(Information Propagation)를 약화시킬 수 있다. 적절한 초기화 전략(Initialization Strategy)은 계층 전체에서 활성화 분산(Activation Variance)과 기울기 분산(Gradient Variance)을 유지하여 학습 초기 단계에서 신호가 심각하게 왜곡될 가능성을 감소시키는 것을 목표로 한다.

자비에 초기화(Xavier Initialization)는 계층 사이의 신호 분산(Signal Variance)을 균형 있게 유지하도록 설계되었으며, 일반적으로 tanh와 같은 활성화 함수와 함께 사용된다. He 초기화(He Initialization)는 입력 연결(Input Connection)의 개수에 따라 가중치 분산(Weight Variance)을 조정함으로써 정류 활성화 함수(Rectified Activation Function)의 동작 특성을 고려한다. 이러한 방법은 유용한 초기 조건(Initial Condition)을 제공하지만, 전체 최적화 과정에서 안정적인 기울기를 보장하는 것은 아니다.

학습률(Learning Rate)은 특정 역전파 과정에서 기울기의 초기 크기를 직접 결정하기보다는 비정상적인 기울기가 초래하는 결과에 영향을 미친다. 큰 학습률은 과도한 매개변수 갱신을 생성함으로써 기울기 폭발의 영향을 증폭시킬 수 있다. 반대로 학습률을 감소시키면 갱신 안정성(Update Stability)을 향상시킬 수 있지만, 기울기가 이미 소실된 경우에는 의미 있는 학습 신호를 독립적으로 복원할 수 없다.

잘못된 역전파 구현(Backward Propagation Implementation)은 자연적으로 발생하는 기울기 불안정성과 매우 유사한 증상을 생성할 수 있다. 누락된 정규화 계수(Normalization Factor), 잘못된 행렬 전치(Matrix Transposition), 중복된 미분 계산(Duplicated Derivative Computation), 의도하지 않은 기울기 누적(Gradient Accumulation)은 인위적으로 기울기를 증폭하거나 억제할 수 있다. 따라서 신경망 아키텍처(Network Architecture)를 수정하기 전에 개발자는 각각의 역전파 연산(Backward Operation)이 수학적으로 정확하게 구현되었는지 검증해야 한다.

기울기 검사(Gradient Checking)는 구현 결함(Implementation Defect)과 실제 기울기 전파 문제(Gradient Propagation Problem)를 구분하기 위한 체계적인 방법(Systematic Method)을 제공한다. 역전파를 통해 계산된 해석적 기울기(Analytical Gradient)는 유한 차분법(Finite Difference)을 통해 얻은 수치적 근사값(Numerical Approximation)과 비교할 수 있다. 작고 결정론적인 신경망(Deterministic Neural Network)에서 이러한 비교를 수행하면 국소 미분값과 매개변수 기울기(Parameter Gradient)가 의도된 손실 함수와 일관되게 계산되는지 확인할 수 있다.

계층별 기울기 모니터링(Layer-Wise Gradient Monitoring)은 신경망 전체에서 학습 신호가 어떻게 변화하는지에 대한 유용한 정보를 제공한다. 개발자는 최종 손실(Final Loss)이나 전역 기울기 크기(Global Gradient Magnitude)만을 조사하는 대신 개별 계층의 기울기 노름(Gradient Norm)을 계산할 수 있다. 신경망의 깊이에 따라 이러한 측정값을 비교하면 기울기가 점진적으로 증가하는지, 감소하는지, 또는 비교적 일관된 수치 범위(Numerical Range)를 유지하는지 확인할 수 있다.

절대적인 기울기값(Absolute Gradient Value)만으로는 최적화 동작(Optimization Behavior)을 완전히 설명할 수 없으므로 기울기 노름은 매개변수 크기(Parameter Magnitude)와 함께 해석되어야 한다. 매개변수 갱신 크기(Parameter Update Magnitude)와 매개변수 크기 사이의 비율은 상대적인 학습 규모(Relative Scale of Learning)에 대한 추가적인 정보를 제공한다. 극도로 작은 비율은 비효율적인 갱신을 나타낼 수 있으며, 비정상적으로 큰 비율은 이전에 학습된 표현(Learned Representation)을 손상시키는 불안정한 변화를 나타낼 수 있다.

활성화 모니터링(Activation Monitoring)은 역전파에 영향을 미치는 순방향 계산 조건(Forward Computational Condition)을 드러냄으로써 기울기 분석(Gradient Analysis)을 보완한다. 포화된 시그모이드 또는 tanh 활성화값, 과도한 활성화 이전 값의 크기(Pre-Activation Magnitude), 높은 비율의 비활성 ReLU 유닛(Inactive ReLU Unit)은 기울기가 약해지거나 사라지는 원인을 설명할 수 있다. 활성화 분포와 기울기 분포(Gradient Distribution)를 함께 조사하면 신경망의 내부 동작(Internal Network Behavior)을 더욱 종합적으로 이해할 수 있다.

기울기 폭발은 학습 손실(Training Loss)의 갑작스러운 증가, 극단적인 매개변수값(Extreme Parameter Value), NaN(Not a Number) 또는 Inf(Infinity)의 출현과 관련되는 경우가 많다. 그러나 기울기 폭발이 발생하기 위해 반드시 수치적 실패(Numerical Failure)가 나타나야 하는 것은 아니다. 모든 값이 유한한 상태에서도 신경망은 상당한 최적화 불안정성(Optimization Instability)을 경험할 수 있으므로, 지속적인 기울기 크기 모니터링(Continuous Gradient Magnitude Monitoring)은 유효하지 않은 값의 탐지(Invalid-Value Detection)에만 의존하는 것보다 더욱 유용한 정보를 제공한다.

기울기 소실은 학습이 수치적으로 안정적인 상태를 유지하면서도 느리게 진행되거나 후반 계층(Later Layer)에 집중될 수 있으므로 상대적으로 명확하지 않은 증상을 나타내는 경우가 많다. 출력 계층(Output Layer)은 계속 적응하는 반면 초기 계층은 거의 변화하지 않을 수 있다. 이러한 불균형(Imbalance)은 전체 학습 손실(Overall Training Loss)이 제한적으로 개선되는 상황에서도 신경망이 효과적인 계층적 표현(Hierarchical Representation)을 형성하는 것을 방해할 수 있다.

기울기 클리핑(Gradient Clipping)은 기울기 폭발을 제어하기 위해 널리 사용되는 기법이다. 이 기법은 기울기가 최적화 알고리즘에 전달되기 전에 그 크기를 제한하여 개별 갱신(Individual Update)이 지나치게 커지는 것을 방지한다. 전역 노름 클리핑(Global Norm Clipping)은 결합된 기울기 벡터(Combined Gradient Vector)의 노름이 사전에 정의된 임계값(Predefined Threshold)을 초과할 때 전체 벡터의 크기를 재조정한다. 반면 값 클리핑(Value Clipping)은 개별 기울기 요소(Gradient Element)를 지정된 범위로 독립적으로 제한한다.

기울기 클리핑은 최적화 안정성(Optimization Stability)을 향상시킬 수 있지만, 기울기 폭발의 근본적인 원인(Underlying Cause)을 제거하지는 못한다. 빈번한 클리핑(Frequent Clipping)은 부적절한 초기화, 과도한 활성화값의 크기, 불안정한 순환 계산(Recurrent Computation), 잘못된 역전파 연산이 존재한다는 것을 나타낼 수 있다. 따라서 클리핑 임계값(Clipping Threshold)은 모든 신경망에 적용할 수 있는 보편적인 상수(Universal Constant)로 취급하기보다는 관찰된 기울기 통계(Gradient Statistics)를 기반으로 선택해야 한다.

정규화 기법(Normalization Technique)은 중간 표현의 규모(Scale)와 분포(Distribution)를 제어함으로써 기울기 전파를 개선할 수 있다. 배치 정규화(Batch Normalization)와 계층 정규화(Layer Normalization)는 극단적인 활성화값의 크기를 감소시키고 최적화 조건(Optimization Condition)을 개선하는 데 도움이 된다. 그러나 이러한 기법의 효과는 정확한 순전파 및 역전파 구현(Forward and Backward Implementation), 적절한 정규화 차원(Normalization Dimension), 분산 계산(Variance Computation)의 수치적으로 안정적인 처리에 의존한다.

잔차 연결(Residual Connection)은 심층 신경망에서 기울기 흐름(Gradient Flow)을 개선하기 위한 아키텍처 메커니즘(Architectural Mechanism)을 제공한다. 학습된 변환(Learned Transformation)과 함께 항등 경로(Identity Pathway)를 도입함으로써 잔차 구조(Residual Structure)는 기울기가 더욱 짧은 계산 경로(Computational Route)를 통해 전파될 수 있도록 한다. 이러한 경로는 중단 없이 연속되는 비선형 변환(Nonlinear Transformation)에 대한 의존성을 감소시키지만, 기울기 증폭이나 감쇠가 발생할 가능성을 완전히 제거하지는 못한다.

순환 신경망(Recurrent Neural Network, RNN)은 시간에 따른 역전파(Backpropagation Through Time, BPTT)가 순환 상태(Recurrent State)와 관련된 변환을 반복적으로 적용하기 때문에 기울기 불안정성에 특히 취약하다. 긴 시퀀스(Long Sequence)는 미분값 곱셈(Derivative Product)의 긴 연쇄 구조를 생성하여 심각한 기울기 폭발이나 소실을 유발할 수 있다. 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)과 같은 게이트 기반 아키텍처(Gated Architecture)는 더욱 긴 시간 간격(Temporal Interval)에 걸쳐 유용한 학습 신호를 보존하는 데 도움이 되는 메커니즘을 도입한다.

적응형 최적화 알고리즘(Adaptive Optimization Algorithm)은 유효 매개변수 갱신 규모(Effective Parameter Update Scale)를 조정함으로써 기울기 크기의 차이를 부분적으로 보상할 수 있다. 그럼에도 불구하고 Adam과 RMSProp과 같은 최적화 알고리즘은 기울기 소실로 인해 손실된 정보(Lost Information)를 재구성할 수 없다. 또한 기울기 통계가 지나치게 커지거나 내부 누적 상태(Internal Accumulated State)가 손상되면 이러한 알고리즘 역시 수치적 불안정성(Numerical Instability)에 취약해진다.

체계적인 디버깅 절차(Systematic Debugging Procedure)는 얕은 신경망(Shallow Neural Network), 통제된 초기화(Controlled Initialization), 소규모 데이터셋(Small Dataset)에서 시작해야 한다. 개발자는 순전파 출력(Forward Output)을 검증하고, 해석적 기울기의 유효성을 확인하며, 계층별 기울기 노름을 검사한 후 신경망의 깊이를 점진적으로 증가시킬 수 있다. 이러한 통제된 진행 방식(Controlled Progression)은 기울기 불안정성이 발생하는 조건을 분리하고, 여러 상호작용 요인(Interacting Factor)이 근본적인 원인을 불명확하게 만드는 것을 방지하는 데 도움이 된다.

궁극적으로 기울기 폭발과 기울기 소실은 수학적 구조(Mathematical Structure), 수치 계산(Numerical Computation), 최적화 동역학(Optimization Dynamics)이 상호 연결되어 발생하는 결과로 이해해야 한다. 신뢰할 수 있는 신경망 구현(Reliable Neural Network Implementation)을 위해서는 적절한 초기화, 안정적인 활성화 함수(Stable Activation Function), 정확한 역전파(Correct Backward Propagation), 지속적인 기울기 모니터링(Continuous Gradient Monitoring), 적절한 아키텍처 보호 장치(Architectural Safeguard)가 필요하다. 이러한 실천 방법은 점차 복잡해지는 신경망을 처음부터 구현하고 안정적으로 학습시키기 위한 기반을 확립한다.

## 06.03 Loss Not Decreasing Debugging

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

학습 손실(Training Loss)이 감소하지 않는 현상은 신경망을 처음부터 구현(From Scratch Implementation)할 때 발생하는 가장 일반적인 문제 중 하나이다. 명시적인 실행 시간 오류(Runtime Error)와 달리 이러한 현상은 모든 계산 연산(Computational Operation)이 정상적으로 실행되는 것처럼 보이는 상황에서도 발생할 수 있다. 신경망은 예측값(Prediction)을 생성하고, 기울기(Gradient)를 계산하며, 매개변수(Parameter)를 갱신하지만 최적화 과정(Optimization Process)은 목적 함수(Objective Function)의 의미 있는 개선을 달성하지 못한다.

이러한 문제를 진단하려면 수학적 구현 오류(Mathematical Implementation Error), 수치적 불안정성(Numerical Instability), 부적절한 최적화 설정(Optimization Setting), 학습 데이터(Training Data)의 결함을 구분해야 한다. 이러한 요인들은 유사한 손실 패턴(Loss Pattern)을 생성하는 경우가 많으므로 직접적인 원인 식별이 어렵다. 따라서 체계적인 디버깅 전략(Systematic Debugging Strategy)은 신경망 아키텍처(Network Architecture)를 즉시 수정하거나 다른 최적화 알고리즘(Optimizer)을 선택하기보다는 전체 학습 파이프라인(Training Pipeline)을 조사해야 한다.

첫 번째 단계는 관찰된 손실 동작(Loss Behavior)이 실제로 학습 실패(Training Failure)를 나타내는지 판단하는 것이다. 미니배치 학습(Mini-Batch Training)은 개별 배치(Batch)가 서로 다른 샘플(Sample)과 통계적 특성(Statistical Characteristic)을 포함하기 때문에 자연스럽게 변동(Fluctuation)을 발생시킨다. 일시적인 손실 증가는 반드시 구현 결함(Implementation Defect)을 의미하지 않는다. 개발자는 최적화가 비효율적인 상태에 도달했다고 결론짓기 전에 에포크별 평균 손실(Average Epoch Loss)과 장기적인 추세(Long-Term Trend)를 조사해야 한다.

초기 손실값(Initial Loss Value)은 구현 정확성(Implementation Correctness)을 평가하기 위한 중요한 기준을 제공한다. 10개의 클래스(Class)를 포함하고 예측 확률(Predicted Probability)이 대략 균등하게 분포하는 분류 문제(Classification Problem)에서 기대 교차 엔트로피 손실(Expected Cross-Entropy Loss)은 약 2.303이다. 이 값과 상당한 차이가 있는 초기 손실은 비정상적인 초기화(Initialization), 잘못된 확률 정규화(Probability Normalization), 일관되지 않은 목표값 인코딩(Target Encoding), 부적절하게 구현된 손실 함수(Loss Function)를 나타낼 수 있다.

잘못된 예측값은 역전파(Backward Propagation)가 수학적으로 정확한 경우에도 의미 있는 최적화를 방해할 수 있으므로 순전파 과정(Forward Propagation Process)을 검증하는 것이 필수적이다. 각 계층(Layer)은 작고 결정론적인 입력(Deterministic Input)과 수동으로 검증할 수 있는 매개변수값(Manually Verifiable Parameter Value)을 사용하여 조사해야 한다. 중간 출력(Intermediate Output)은 행렬 곱셈(Matrix Multiplication), 편향 덧셈(Bias Addition), 활성화 함수(Activation Function), 정규화(Normalization)를 포함하는 의도된 수학적 연산(Mathematical Operation)과 일치해야 한다.

NumPy 기반 구현(NumPy-Based Implementation)에서는 브로드캐스팅(Broadcasting)이 명시적인 오류 없이 의도하지 않은 계산을 유발할 수 있으므로 텐서 차원(Tensor Dimension)에 특별한 주의를 기울여야 한다. N×1 형상(Shape)의 예측 배열(Prediction Array)과 N 형상의 목표 배열(Target Array)을 연산하면 N개의 개별 예측 오차(Prediction Error)가 아닌 N×N 차이 행렬(Difference Matrix)이 생성될 수 있다. 결과적으로 손실은 수치적으로 유효한 상태를 유지하지만, 의도된 목적 함수와 완전히 다른 최적화 목적 함수(Optimization Objective)를 나타내게 된다.

손실 함수는 출력 표현(Output Representation) 및 학습 과제(Learning Task)와 일관성을 유지해야 한다. 교차 엔트로피(Cross-Entropy)를 사용하는 분류 모델(Classification Model)은 로짓(Logit), 확률(Probability), 목표 레이블(Target Label)을 적절하게 처리해야 하며, 회귀 모델(Regression Model)은 일반적으로 연속적인 예측값(Continuous Prediction)과 수치적 목표값(Numerical Target)을 사용한다. 소프트맥스(Softmax)를 두 번 적용하거나 확률값을 입력으로 요구하는 손실 함수에 원시 로짓(Raw Logit)을 전달하면 잘못된 최적화 동작(Optimization Behavior)이 발생할 수 있다.

손실 축소 연산(Loss Reduction Operation) 역시 미묘한 오류를 유발할 수 있다. 배치 전체의 손실에 대한 평균(Mean)을 계산하는 대신 합계(Sum)를 계산하면 목적 함수와 이에 대응하는 기울기의 규모(Scale)가 변화한다. 순전파 손실(Forward Loss)이 평균 연산을 사용하는 반면 역전파가 합계 연산을 사용하면 결과적으로 계산된 미분값(Derivative)은 일관성을 상실한다. 이러한 불일치(Discrepancy)는 배치 크기(Batch Size)가 변화함에 따라 최적화 불안정성(Optimization Instability)이나 비효율적인 학습(Ineffective Learning)을 유발할 수 있다.

순방향 계산(Forward Computation)의 정확성을 확립한 이후에는 역전파를 조사해야 한다. 모든 계층은 국소 미분값(Local Derivative)을 정확하게 계산하고 연쇄 법칙(Chain Rule)에 따라 전달받은 기울기(Incoming Gradient)와 결합해야 한다. 잘못된 미분 공식(Derivative Formula), 누락된 항(Missing Term), 부적절한 행렬 전치(Matrix Transposition), 일관되지 않은 스케일링 계수(Scaling Factor)는 최적화 알고리즘이 의도된 손실을 감소시키는 방향으로 이동하는 것을 방해할 수 있다.

기울기 검사(Gradient Checking)는 해석적 미분값(Analytical Derivative)을 수치적 근사값(Numerical Approximation)과 비교하여 검증하는 신뢰할 수 있는 방법을 제공한다. 개별 매개변수에 작은 섭동(Perturbation)을 적용하고 이에 따른 손실의 변화를 관찰함으로써 개발자는 유한 차분법(Finite Difference)을 사용하여 기대 기울기(Expected Gradient)를 추정할 수 있다. 수치적 기울기(Numerical Gradient)와 해석적 기울기(Analytical Gradient) 사이에 상당한 불일치가 존재한다면 본격적인 학습(Full-Scale Training)을 지속하기 전에 역전파 구현(Backward Implementation)을 추가로 조사해야 한다.

유용한 진단 실험(Diagnostic Experiment) 중 하나는 고정된 입력 배치(Fixed Input Batch)에 대해 단일 경사 하강법 갱신(Single Gradient Descent Update)이 손실을 감소시키는지 조사하는 것이다. 충분히 작은 학습률(Learning Rate)과 매끄러운 목적 함수(Smooth Objective)의 0이 아닌 기울기(Nonzero Gradient)가 주어졌을 때, 정확하게 계산된 하강 방향(Descent Direction)은 일반적으로 손실 감소를 유도해야 한다. 이러한 통제된 조건(Controlled Condition)에서 반복적으로 실패한다면 잘못된 기울기 부호(Gradient Sign), 부정확한 미분값, 결함이 있는 매개변수 갱신 로직(Parameter Update Logic)이 존재할 가능성이 있다.

최적화 알고리즘 구현(Optimizer Implementation)은 신경망 계층과 독립적으로 검증되어야 한다. 표준 경사 하강법(Standard Gradient Descent)에서는 학습률과 해당 기울기를 곱한 값을 기존 매개변수에서 빼는 방식으로 매개변수를 갱신한다. 실수로 기울기에 비례하는 값을 더하면 의도된 최적화 방향(Optimization Direction)이 반전된다. 잘못된 매개변수 참조(Parameter Reference)나 임시 배열 복사본(Temporary Array Copy)에 적용된 갱신 역시 실제 모델 매개변수(Model Parameter)가 변화하는 것을 방해할 수 있다.

매개변수 등록(Parameter Registration)은 무증상 학습 실패(Silent Training Failure)를 유발할 수 있는 또 다른 잠재적 원인이다. 사용자 정의 프레임워크(Custom Framework)는 학습 가능한 모든 가중치(Trainable Weight)와 편향(Bias)이 최적화 알고리즘에 올바르게 제공되도록 보장해야 한다. 특정 매개변수가 매개변수 집합(Parameter Collection)에서 누락되면 해당 기울기가 정확하게 계산되더라도 실제 갱신은 발생하지 않을 수 있다. 최적화 전후의 매개변수값을 비교하면 이러한 연결이 단절된 구성요소(Disconnected Component)를 식별하는 데 도움이 된다.

기울기 누적(Gradient Accumulation)과 초기화 연산(Reset Operation)은 의도된 학습 절차(Training Procedure)와 일관성을 유지해야 한다. 독립적인 미니배치(Mini-Batch) 사이에서 기울기를 초기화하지 않으면 이전에 계산된 미분값이 의도하지 않게 누적될 수 있다. 반대로 역전파 이후이면서 최적화 알고리즘의 갱신 이전에 기울기를 초기화하면 학습 신호(Learning Signal)가 완전히 제거된다. 이러한 두 가지 오류는 모두 손실이 기대한 방식으로 감소하는 것을 방해할 수 있다.

학습률은 손실 감소(Loss Reduction)를 결정하는 가장 영향력 있는 요인 중 하나이다. 지나치게 큰 학습률은 매개변수 갱신이 더 낮은 손실을 갖는 영역을 지나치도록 만들어 오버슈팅(Overshooting), 진동(Oscillation), 발산(Divergence)을 유발할 수 있다. 지나치게 작은 학습률은 무시할 수 있을 정도로 작은 매개변수 변화(Parameter Change)를 생성할 수 있으므로 기울기가 정확하게 계산되고 최적화 방향이 적절한 경우에도 손실이 일정하게 유지되는 것처럼 보일 수 있다.

학습률 실험(Learning Rate Experiment)은 동일한 모델 초기화(Model Initialization)와 학습 데이터를 사용하는 통제된 조건에서 수행해야 한다. 서로 다른 자릿수 규모(Order of Magnitude)에 걸쳐 여러 학습률을 테스트하면 최적화 민감도(Optimization Sensitivity)와 구현 결함을 구분하는 데 도움이 된다. 단순한 학습 문제(Simple Learning Problem)에서 테스트한 어떤 학습률도 의미 있는 개선을 생성하지 못한다면 계산 파이프라인(Computational Pipeline)에 대한 더욱 심층적인 조사가 필요하다.

가중치 초기화(Weight Initialization)는 학습 초기 단계(Early Stage of Training)에서 손실이 감소하기 시작하는지 여부에 상당한 영향을 미칠 수 있다. 지나치게 큰 가중치는 활성화 함수를 포화 영역(Saturated Region)으로 이동시키거나 불안정한 출력(Unstable Output)을 생성할 수 있다. 지나치게 작은 가중치는 신호 전파(Signal Propagation)를 약화시킬 수 있으며, 뉴런(Neuron) 사이의 동일한 초기화(Identical Initialization)는 대칭성(Symmetry)을 유지하여 신경망이 다양한 표현(Diverse Representation)을 학습하는 능력을 제한할 수 있다.

기울기가 지속적으로 작게 유지되거나 0이 되는 경우에는 활성화 함수를 조사해야 한다. 포화된 시그모이드(Saturated Sigmoid)와 쌍곡 탄젠트(Hyperbolic Tangent, tanh) 함수는 역방향 학습 신호(Backward Learning Signal)를 억제할 수 있으며, 비활성 ReLU 뉴런(Inactive ReLU Neuron)은 활성화 함수를 통해 기울기를 전달받지 못할 수 있다. 활성화 분포(Activation Distribution)와 계층별 기울기 크기(Layer-Wise Gradient Magnitude)를 모니터링하면 신경망이 학습을 위한 유효한 계산 경로(Computational Pathway)를 갖추고 있는지 판단하는 데 도움이 된다.

기울기 폭발(Exploding Gradient)과 기울기 소실(Vanishing Gradient)은 근본적인 수학적 구현(Mathematical Implementation)이 정확한 경우에도 효과적인 손실 감소를 방해할 수 있다. 기울기 폭발은 불안정한 매개변수 갱신(Unstable Parameter Update)과 급격한 손실 증가(Abrupt Loss Increase)를 유발할 수 있으며, 기울기 소실은 초기 계층(Early Layer)을 거의 변화하지 않는 상태로 유지할 수 있다. 따라서 기울기 노름(Gradient Norm)은 수치적 예외(Numerical Exception)가 발생했을 때만 평가하는 것이 아니라 전체 학습 과정에서 지속적으로 모니터링해야 한다.

손실이 일정하게 유지되거나 진동하거나 정의되지 않은 상태가 되는 경우에는 수치적 안정성(Numerical Stability)도 고려해야 한다. NaN(Not a Number)과 Inf(Infinity)는 불안정한 지수 함수(Exponential Function), 로그 계산(Logarithmic Computation), 나눗셈 연산(Division Operation), 과도한 매개변수 크기(Parameter Magnitude)에서 발생할 수 있다. 활성화값(Activation), 기울기, 최적화 알고리즘 상태(Optimizer State), 모델 매개변수에 대한 명시적인 수치 검증(Explicit Numerical Validation)은 부동소수점 실패(Floating-Point Failure)가 최적화를 방해하고 있는지 식별하는 데 도움이 된다.

정확하게 구현된 신경망도 일관되지 않거나 잘못 준비된 샘플로부터 신뢰할 수 있는 학습을 수행하기 어려우므로 입력 데이터 품질(Input Data Quality) 역시 중요하다. 개발자는 입력 특징(Input Feature)이 의미 있는 정보를 포함하는지, 수치 범위(Numerical Range)가 적절한지, 목표 레이블이 올바른 관측값(Observation)과 대응하는지 검증해야 한다. 잘못된 샘플과 레이블의 정렬(Incorrect Sample-Label Alignment)은 본래 학습 가능한 문제(Learnable Problem)를 사실상 무작위적인 문제(Random Problem)처럼 보이게 만들 수 있다.

특징 스케일링(Feature Scaling)은 최적화 동작에 상당한 영향을 미칠 수 있으며, 특히 기본적인 경사 하강법(Basic Gradient Descent)을 사용하여 학습되는 신경망에서 그 영향이 크다. 수치 범위가 극단적으로 다른 입력 특징은 불균형한 기울기(Poorly Balanced Gradient)와 불리한 최적화 조건(Optimization Condition)을 생성할 수 있다. 적절한 표준화(Standardization) 또는 정규화는 수렴(Convergence)을 개선할 수 있지만, 전처리(Preprocessing)는 일관되게 적용되어야 하며 관련 통계값(Statistics)은 학습 데이터만을 사용하여 계산해야 한다.

학습 루프(Training Loop)는 순전파, 손실 계산(Loss Computation), 역전파, 매개변수 갱신이 올바른 순서(Correct Sequence)로 수행되는지 확인하기 위해 조사해야 한다. 누락된 최적화 알고리즘 갱신 단계(Optimizer Step), 오래된 활성화 캐시(Outdated Activation Cache), 잘못 재사용된 예측 배열은 연속적인 학습 반복(Training Iteration) 사이의 연결을 단절시킬 수 있다. 각 반복 과정에서는 현재 매개변수(Current Parameter)와 이에 대응하는 순방향 계산을 사용하여 기울기를 계산해야 한다.

프레임워크가 드롭아웃(Dropout)이나 배치 정규화(Batch Normalization)를 지원하는 경우, 학습 모드(Training Mode)와 평가 모드(Evaluation Mode)는 추가적인 복잡성(Complexity)을 유발한다. 평가 과정에서 드롭아웃을 잘못 적용하면 일관되지 않은 손실 측정값(Loss Measurement)이 생성될 수 있으며, 배치 정규화 통계(Batch Normalization Statistics)를 부적절하게 처리하면 예측값이 왜곡될 수 있다. 개발자는 모드 의존적 동작(Mode-Dependent Behavior)이 정확하게 구현되었는지, 보고된 손실이 의도된 계산 조건(Computational Condition)에 대응하는지 검증해야 한다.

규제(Regularization) 역시 감소하지 않는 손실의 해석에 영향을 미칠 수 있다. 과도한 가중치 감쇠(Weight Decay), 높은 드롭아웃 확률(Dropout Probability), 불균형하게 큰 페널티 항(Penalty Term)은 신경망의 학습 용량(Learning Capacity)을 제한할 수 있다. 디버깅 과정에서 규제를 일시적으로 비활성화(Temporary Disabling)하면 개발자는 추가적인 제약조건(Additional Constraint) 없이 기본 모델(Base Model)과 최적화 파이프라인(Optimization Pipeline)이 성공적으로 학습할 수 있는지 판단할 수 있다.

가장 효과적인 진단 기법(Diagnostic Technique) 중 하나는 매우 작은 데이터셋(Small Dataset)에 의도적으로 과적합(Deliberate Overfitting)시키는 것이다. 충분한 표현력(Expressive Capacity)을 갖춘 신경망은 규제가 비활성화되어 있고 최적화 설정이 적절한 경우 일반적으로 소수의 일관된 학습 샘플(Consistent Training Sample)을 학습할 수 있어야 한다. 이러한 단순화된 환경(Simplified Environment)에서도 손실 감소에 실패한다면 구현이나 학습 구성(Training Configuration)에 대한 추가적인 조사가 필요하다는 강력한 증거가 된다.

최소 기준 모델(Minimal Baseline Model)은 디버깅 과정을 더욱 단순화할 수 있다. 선형 회귀(Linear Regression), 로지스틱 회귀(Logistic Regression), 얕은 다층 퍼셉트론(Shallow Multilayer Perceptron)은 동작을 상대적으로 쉽게 검증할 수 있는 계산 구조(Computational Structure)를 제공한다. 기준 모델(Baseline Model)이 성공적인 학습을 입증한 이후에는 추가적인 계층, 활성화 함수, 정규화 메커니즘(Normalization Mechanism), 최적화 알고리즘 기능(Optimizer Feature)을 점진적으로 도입하여 새롭게 발생하는 실패(Emerging Failure)의 원인을 분리할 수 있다.

학습 로그(Training Log)는 손실값(Loss Value) 자체보다 더욱 다양한 정보를 기록해야 한다. 학습률, 매개변수 노름(Parameter Norm), 기울기 노름, 갱신 크기(Update Magnitude), 활성화 통계(Activation Statistics), 예측 분포(Prediction Distribution)는 최적화 동작에 대한 상호 보완적인 정보(Complementary Information)를 제공한다. 이러한 측정값을 함께 조사하면 학습 신호를 전혀 전달받지 못하는 신경망과 유효한 기울기를 전달받지만 비효율적이거나 불안정한 매개변수 갱신을 수행하는 신경망을 구분하는 데 도움이 된다.

지속적인 학습 실패(Persistent Training Failure)를 조사할 때 재현성(Reproducibility)은 필수적이다. 디버깅 실험(Debugging Experiment)의 비교 가능성(Comparability)을 유지할 수 있도록 난수 시드(Random Seed), 초기 매개변수(Initial Parameter), 데이터셋 분할(Dataset Partition), 배치 순서(Batch Ordering), 구성 설정(Configuration Setting)을 보존해야 한다. 여러 변수를 동시에 변경하면 어떤 수정 사항(Modification)이 수렴을 개선하거나 저하시키는지 식별하기 어렵다. 통제된 실험(Controlled Experiment)은 실제 실패 원인(Actual Cause of Failure)에 대한 더욱 강력한 증거를 제공한다.

궁극적으로 감소하지 않는 손실에 대한 디버깅(Loss Not Decreasing Debugging)은 신경망 학습을 상호 연결된 수학적 및 계산적 시스템(Interconnected Mathematical and Computational System)으로 다루는 것을 요구한다. 정확한 순전파(Correct Forward Propagation), 검증된 기울기(Validated Gradient), 신뢰할 수 있는 매개변수 갱신(Reliable Parameter Update), 적절한 초기화(Appropriate Initialization), 안정적인 수치 연산(Stable Numerical Operation), 일관된 학습 데이터(Consistent Training Data)는 함께 정상적으로 동작해야 한다. 이러한 구성요소에 대한 체계적인 검증(Systematic Verification)은 신경망을 처음부터 구현하여 성공적으로 최적화하기 위한 신뢰할 수 있는 기반(Dependable Foundation)을 확립한다.

## 06.04 Weight Initialization Issues

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

가중치 초기화(Weight Initialization)는 학습이 시작되는 초기 조건(Initial Condition)을 결정하기 때문에 신경망 구현(Neural Network Implementation)의 핵심적인 구성요소이다. 최적화(Optimization)가 수행되기 이전부터 가중치의 분포(Distribution)와 크기(Magnitude)는 활성화값(Activation Value), 기울기 전파(Gradient Propagation), 손실 함수(Loss Function)의 전반적인 동작에 영향을 미친다. 부적절한 초기화는 수학적으로 정확하게 구현된 신경망조차 효과적으로 학습하지 못하게 할 수 있다.

신경망을 처음부터 구현(From Scratch Implementation)할 때 개발자는 기존 프레임워크(Framework)의 기본 동작(Default Behavior)에 의존하는 대신 학습 가능한 매개변수(Trainable Parameter)의 초기화 방법을 명시적으로 정의해야 한다. 이러한 책임에는 확률 분포(Probability Distribution)의 선택, 스케일링 계수(Scaling Factor)의 결정, 계층 차원(Layer Dimension)의 계산, 난수 생성(Random Number Generation)의 관리가 포함된다. 이러한 연산에서 발생하는 오류는 일반적인 실행 과정에서 탐지되지 않는 미묘한 문제를 유발할 수 있다.

가장 근본적인 초기화 문제(Initialization Issue) 중 하나는 계층(Layer) 내부의 모든 가중치에 동일한 값을 할당하는 것이다. 뉴런(Neuron)이 동일한 입력을 전달받고 동일한 매개변수(Parameter)를 가지면 동일한 출력을 생성하고 동일한 기울기(Gradient)를 전달받을 수 있다. 이러한 조건에서는 이후의 최적화 과정에서도 대칭성(Symmetry)이 유지되므로 개별 뉴런이 서로 다른 표현(Distinct Representation)을 형성하지 못하고 신경망의 유효 학습 용량(Effective Learning Capacity)이 감소한다.

영 초기화(Zero Initialization)는 매개변수 대칭성(Parameter Symmetry)을 제거하지 못했을 때 발생하는 결과를 보여준다. 편향(Bias)을 0으로 초기화하는 것은 일반적으로 허용되지만, 다층 신경망(Multilayer Neural Network)의 모든 가중치를 0으로 초기화하면 효과적인 학습이 방해될 수 있다. 활성화 함수(Activation Function)와 신경망 구조(Network Structure)에 따라 일부 기울기 역시 0이 될 수 있으며, 결과적으로 신경망의 상당 부분이 최적화 과정에 참여하지 못하게 된다.

무작위 초기화(Random Initialization)는 개별 가중치에 서로 다른 초기값(Initial Value)을 할당함으로써 대칭성 문제(Symmetry Problem)를 해결한다. 그러나 무작위성(Randomness)만으로 성공적인 학습이 보장되는 것은 아니다. 선택된 분포의 통계적 특성(Statistical Property)은 각 계층의 차원과 활성화 함수의 특성에 적합해야 한다. 부적절하게 스케일링된 무작위 가중치(Random Weight)는 매개변수 대칭성이 성공적으로 제거된 경우에도 불안정성(Instability)을 유발할 수 있다.

지나치게 큰 초기 가중치(Initial Weight)는 신경망의 바람직한 동작 범위(Operating Range)를 초과하는 크기의 활성화값을 생성하는 경우가 많다. 시그모이드(Sigmoid)와 쌍곡 탄젠트(Hyperbolic Tangent, tanh) 함수는 미분값(Derivative)이 0에 가까워지는 포화 영역(Saturated Region)에 진입할 수 있다. 큰 가중치는 역전파(Backward Propagation) 과정에서 기울기를 증폭시켜 불안정한 매개변수 갱신(Parameter Update), 급격하게 증가하는 손실, 부동소수점 오버플로(Floating-Point Overflow)를 유발할 수도 있다.

지나치게 작은 초기 가중치는 연속적인 계층을 통과하는 신호(Signal)를 점진적으로 약화시킴으로써 다른 유형의 문제를 유발한다. 서로 다른 입력 샘플(Input Sample)에 대한 활성화값을 거의 구분할 수 없게 될 수 있으며, 초기 계층(Early Layer)에 도달하는 기울기는 극도로 작아질 수 있다. 수치 계산(Numerical Computation)이 유효한 상태를 유지하더라도 신경망은 느린 수렴(Slow Convergence)을 나타내거나 유용한 중간 표현(Intermediate Representation)을 형성하지 못할 수 있다.

추가적인 계층이 도입됨에 따라 가중치 초기화와 신경망 깊이(Network Depth) 사이의 관계는 점차 중요해진다. 활성화 분산(Activation Variance)이나 기울기 분산(Gradient Variance)의 작은 편차(Deviation)도 반복적인 변환(Transformation)을 통해 누적될 수 있다. 따라서 얕은 신경망(Shallow Neural Network)에서 만족스러운 것으로 보이는 초기화 전략(Initialization Strategy)도 개별 계층이 정확하게 구현된 경우에도 더욱 깊은 아키텍처(Deep Architecture)에서는 부적합해질 수 있다.

분산 보존 초기화(Variance-Preserving Initialization)는 연속적인 계층 전체에서 신호의 통계적 규모(Statistical Scale)를 비교적 일관되게 유지하는 것을 목표로 한다. 입력 분포(Input Distribution)와 매개변수 독립성(Parameter Independence)에 관한 단순화된 가정(Simplifying Assumption)하에서 선형 변환(Linear Transformation)의 분산(Variance)은 입력 연결(Incoming Connection)의 개수와 가중치 분산(Weight Variance)에 의존한다. 초기화 방법은 이러한 관계를 활용하여 체계적인 신호 증폭(Signal Amplification)이나 감쇠(Signal Attenuation)를 감소시킨다.

입력 연결 수(Fan-In)와 출력 연결 수(Fan-Out)의 개념은 적절한 초기화 규모(Initialization Scale)를 계산하는 데 필수적인 정보를 제공한다. 입력 연결 수는 하나의 뉴런에 기여하는 입력 연결의 개수를 나타내며, 출력 연결 수는 하나의 입력 유닛(Input Unit)과 연결된 출력 연결(Outgoing Connection)의 개수를 나타낸다. 이러한 차원을 잘못 해석하면 부적절한 가중치 분포(Weight Distribution)가 생성될 수 있으며, 특히 서로 다른 계층이 서로 다른 매개변수 배치 구조(Parameter Layout)를 사용하는 경우 이러한 문제가 두드러진다.

글로로 초기화(Glorot Initialization)라고도 알려진 자비에 초기화(Xavier Initialization)는 순전파(Forward Propagation)와 역전파의 통계적 요구사항(Statistical Requirement) 사이의 균형을 유지한다. 일반적으로 사용되는 공식(Formulation)은 입력 연결 수와 출력 연결 수의 합으로 2를 나눈 값을 가중치 분산으로 할당한다. 이러한 접근 방식은 기본적인 가정이 합리적으로 충족되는 경우 tanh와 같이 대략적으로 대칭적인 활성화 함수(Symmetric Activation Function)를 사용하는 많은 신경망에 특히 적합하다.

자비에 초기화는 정규 분포(Normal Distribution) 또는 균등 분포(Uniform Distribution)를 사용하여 구현할 수 있다. 정규 분포 공식(Normal Formulation)에서 표준편차(Standard Deviation)는 입력 연결 수와 출력 연결 수의 합으로 2를 나눈 값의 제곱근(Square Root)이다. 균등 분포 공식(Uniform Formulation)에서는 동일한 합으로 6을 나눈 값의 제곱근을 사용하여 샘플링 경계(Sampling Boundary)를 결정한다. 이러한 공식을 혼동하면 의도된 통계적 특성이 변화하게 된다.

카이밍 초기화(Kaiming Initialization)라고도 알려진 He 초기화(He Initialization)는 ReLU와 같은 정류 활성화 함수(Rectified Activation Function)의 동작 특성을 고려한다. ReLU는 음의 입력값(Negative Input Value)을 억제하므로 선형 활성화 함수(Linear Activation Function)나 대칭 활성화 함수와는 다른 통계적 동작(Statistical Behavior)을 나타낸다. He 초기화는 활성화 신호(Activation Signal)의 2차 모멘트(Second Moment)가 감소하는 현상을 보상하기 위해 일반적으로 입력 연결 수로 2를 나눈 값을 가중치 분산으로 할당한다.

He 초기화를 구현하려면 분산과 표준편차를 명확하게 구분해야 한다. 입력 연결 수로 2를 나눈 값을 표준편차로 설정한 정규 분포는 의도된 분산을 생성하지 않는다. 대신 표준편차는 해당 값의 제곱근으로 계산해야 한다. 이러한 구분은 정규 분포 샘플링 함수(Normal Sampling Function)가 스케일링 인수(Scaling Argument)로 표준편차를 전달받는 NumPy에서 특히 중요하다.

초기화 전략은 신경망 전체에서 사용되는 활성화 함수와 일관성을 유지해야 한다. 시그모이드, tanh, ReLU, 누설 정류 선형 유닛(Leaky ReLU) 계층에 동일한 초기화 규모를 무분별하게 적용하면 일관되지 않은 활성화 분포(Activation Distribution)와 기울기 분포(Gradient Distribution)가 생성될 수 있다. 활성화 함수별 스케일링 계수(Activation-Specific Scaling Factor)는 비선형 동작(Nonlinear Behavior)의 차이를 고려하는 데 도움이 되지만, 그 효과는 여전히 전체적인 아키텍처 조건(Architectural Context)에 의존한다.

편향 초기화(Bias Initialization)는 편향이 가중치와 동일한 곱셈 변환(Multiplicative Transformation)을 수행하지 않으므로 별도로 고려해야 한다. 무작위로 초기화된 가중치가 이미 필요한 대칭성 제거(Symmetry Breaking)를 제공하기 때문에 편향에는 일반적으로 영 초기화가 사용된다. 그러나 지나치게 큰 초기 편향(Initial Bias)은 활성화 분포를 바람직하지 않은 영역으로 이동시켜 포화(Saturation)를 증가시키거나 상당한 수의 비활성 뉴런(Inactive Neuron)을 생성할 수 있다.

가중치 행렬 방향(Weight Matrix Orientation)은 사용자 정의 신경망 프레임워크(Custom Neural Network Framework)에서 초기화 오류(Initialization Error)를 발생시키는 일반적인 원인이다. 선형 계층(Linear Layer)은 입력×출력(Input-by-Output) 또는 출력×입력(Output-by-Input) 규약을 사용하여 가중치를 저장할 수 있다. 두 표현 방식 모두 정확한 행렬 곱셈(Matrix Multiplication)을 지원할 수 있지만, 초기화 루틴(Initialization Routine)은 특정 차원 순서(Dimension Order)를 가정하는 대신 실제 저장 규약(Storage Convention)에 따라 입력 연결 수와 출력 연결 수를 계산해야 한다.

합성곱 계층(Convolutional Layer)은 매개변수에 공간 커널 차원(Spatial Kernel Dimension)과 채널 연결(Channel Connection)이 포함되므로 추가적인 고려사항을 도입한다. 입력 연결 수는 일반적으로 각 필터(Filter)에 연결된 입력 채널(Input Channel)의 개수와 커널(Kernel)의 공간적 크기(Spatial Size)에 의존한다. 커널 차원(Kernel Dimension)을 무시하거나 그룹화된 연결(Grouped Connection)을 잘못 처리하면 초기화 분산(Initialization Variance)이 상당히 왜곡되어 불안정한 활성화 분포가 생성될 수 있다.

직교 초기화(Orthogonal Initialization)는 직교 구조(Orthogonal Structure) 또는 준직교 구조(Semi-Orthogonal Structure)를 갖는 가중치 행렬(Weight Matrix)을 구성함으로써 신호 전파를 제어하는 또 다른 접근 방식을 제공한다. 이러한 행렬은 선형 변환 과정에서 적절한 차원을 따라 벡터 노름(Vector Norm)을 보존할 수 있다. 그러나 비선형 활성화 함수(Nonlinear Activation Function)와 직사각형 행렬 형상(Rectangular Matrix Shape)은 실제 동작에 영향을 미치므로 직교 초기화만으로 안정적인 기울기(Stable Gradient)를 보장할 수는 없다.

재현 가능한 초기화 실험(Reproducible Initialization Experiment)을 지원하려면 난수 생성을 신중하게 관리해야 한다. 난수 시드(Random Seed)를 설정하면 개발자는 초기 매개변수값(Initial Parameter Value)을 재구성하고 통제된 조건(Controlled Condition)에서 서로 다른 학습 구성(Training Configuration)을 비교할 수 있다. 그러나 개별 계층 생성자(Layer Constructor) 내부에서 동일한 시드를 반복적으로 재설정하면 의도하지 않게 여러 계층에 걸쳐 동일하거나 상관관계가 있는 매개변수 패턴(Correlated Parameter Pattern)이 생성될 수 있다.

초기화 디버깅(Initialization Debugging)은 각 가중치 텐서(Weight Tensor)가 생성된 직후 해당 텐서의 통계적 특성을 검사하는 것에서 시작해야 한다. 유용한 측정값(Measurement)에는 평균(Mean), 표준편차, 분산, 최솟값(Minimum Value), 최댓값(Maximum Value), 매개변수 노름(Parameter Norm)이 포함된다. 이러한 측정값을 선택된 초기화 방법의 이론적 특성(Theoretical Property)과 비교하면 잘못된 스케일링 계수나 예상하지 못한 매개변수 분포(Parameter Distribution)를 식별할 수 있다.

초기화 분포(Initialization Distribution)의 기대 통계값(Expected Statistics)을 모든 샘플링된 텐서(Sampled Tensor)가 정확하게 충족해야 하는 요구사항으로 해석해서는 안 된다. 작은 매개변수 행렬(Parameter Matrix)은 일반적인 샘플링 변동성(Sampling Variability)으로 인해 이론적 평균(Theoretical Mean)과 분산에서 상당한 편차를 나타낼 수 있다. 반복적인 초기화 실험(Repeated Initialization Experiment)이나 더 큰 테스트 행렬(Test Matrix)을 사용하면 실제 구현 오류와 무작위 샘플링(Random Sampling)에 따른 통계적 변동(Statistical Fluctuation)을 구분하는 데 도움이 된다.

활성화 모니터링(Activation Monitoring)은 초기화가 순전파에 어떤 영향을 미치는지에 대한 직접적인 증거(Direct Evidence)를 제공한다. 대표적인 입력 배치(Representative Input Batch)를 학습되지 않은 신경망(Untrained Neural Network)에 전달하면 최적화가 추가적인 변화를 유발하기 이전의 활성화 분포를 조사할 수 있다. 계층을 통과하면서 점진적으로 증가하는 활성화값의 크기, 거의 일정한 출력(Nearly Constant Output), 광범위한 포화(Extensive Saturation)는 초기화 전략이 부적합하다는 것을 나타낼 수 있다.

기울기 모니터링(Gradient Monitoring)은 초기 역전파 과정(Initial Backward Propagation Process)을 조사함으로써 활성화 분석(Activation Analysis)을 보완한다. 첫 번째 최적화 알고리즘 갱신(Optimizer Update) 이전에 기울기를 계산하면 초기화 관련 동작(Initialization-Related Behavior)과 학습 과정에서 발생하는 불안정성을 분리하는 데 도움이 된다. 극도로 큰 기울기 노름(Gradient Norm), 초기 계층에서 무시할 수 있을 정도로 작은 기울기, 비교 가능한 계층 사이의 상당한 기울기 규모(Gradient Scale) 차이는 문제가 있는 초기 조건을 나타낼 수 있다.

초기 손실값(Initial Loss Value)은 또 다른 유용한 진단 신호(Diagnostic Signal)를 제공한다. 분류 과제(Classification Task)에서 작고 비교적 균형 잡힌 초기 로짓(Initial Logit)은 대체로 균등한 클래스 확률(Class Probability)을 생성하는 경우가 많다. 학습 이전부터 극도로 높은 확신도를 갖는 예측(Confident Prediction)은 과도한 가중치 크기나 부적절한 편향값(Bias Value)을 나타낼 수 있다. 그러나 초기 손실의 기대값(Initial Loss Expectation)은 특정 학습 과제, 출력 표현(Output Representation), 손실 함수를 고려해야 한다.

초기화 오류는 학습률(Learning Rate)과 최적화 알고리즘 구현(Optimizer Implementation)으로 인해 발생하는 문제와 구분되어야 한다. 신경망은 적절한 활성화 분포와 기울기 분포로 시작하더라도 지나치게 큰 매개변수 갱신 직후에 불안정해질 수 있다. 첫 번째 최적화 단계(Optimization Step) 전후의 통계값을 비교하면 실패가 초기 매개변수(Initial Parameter)에서 발생했는지, 아니면 이후의 최적화 동역학(Optimization Dynamics)에서 발생했는지 판단하는 데 도움이 된다.

정규화 계층(Normalization Layer)은 중간 표현의 통계적 특성을 제어함으로써 특정 초기화 문제에 대한 민감도(Sensitivity)를 감소시킬 수 있다. 그럼에도 불구하고 배치 정규화(Batch Normalization)와 계층 정규화(Layer Normalization)는 적절한 가중치 초기화의 필요성을 제거하지 않는다. 이러한 계층 자체의 학습 가능한 스케일링 매개변수(Trainable Scaling Parameter)와 이동 매개변수(Shifting Parameter) 역시 정확하게 초기화되어야 하며, 그 동작은 정확한 순전파 및 역전파 구현(Forward and Backward Implementation)에 의존한다.

잔차 아키텍처(Residual Architecture)는 여러 계산 경로(Computational Pathway)가 동일한 출력에 기여하기 때문에 추가적인 초기화 고려사항(Initialization Consideration)을 도입한다. 잔차 변환(Residual Transformation)이 지나치게 큰 초기값을 생성하면 항등 경로(Identity Pathway)를 압도하여 안정적인 신호 전파(Stable Signal Propagation)를 저해할 수 있다. 아키텍처별 초기화 전략(Architecture-Specific Initialization Strategy)은 이러한 기여도(Contribution) 사이의 균형을 유지하고 학습 초기 단계(Early Training)에서 유용한 기울기 흐름(Gradient Flow)을 보존하는 데 도움이 된다.

체계적인 디버깅 실험(Systematic Debugging Experiment)은 아키텍처, 데이터셋(Dataset), 학습률, 최적화 알고리즘(Optimizer), 학습 절차(Training Procedure)를 변경하지 않은 상태에서 여러 초기화 전략을 비교해야 한다. 초기 활성화 통계(Initial Activation Statistics), 기울기 분포, 이후의 손실 곡선(Loss Curve)을 기록하면 개발자는 각 전략의 실제적인 결과(Practical Consequence)를 평가할 수 있다. 서로 다른 난수 시드를 사용하여 실험을 반복하면 관찰된 개선 효과(Observed Improvement)가 일관되게 나타나는지 확인하는 데 도움이 된다.

궁극적으로 가중치 초기화는 부수적인 매개변수 할당 연산(Parameter Assignment Operation)이 아니라 명시적인 공학적 책임(Explicit Engineering Responsibility)으로 다루어져야 한다. 정확한 통계적 스케일링(Statistical Scaling), 적절한 활성화 함수별 초기화 방법(Activation-Specific Initialization Method), 정확한 차원 처리(Dimension Handling), 재현 가능한 무작위 샘플링(Reproducible Random Sampling), 체계적인 모니터링(Systematic Monitoring)은 신뢰할 수 있는 초기 조건을 확립한다. 이러한 실천 방법은 예방 가능한 학습 실패(Avoidable Training Failure)를 감소시키고 점차 복잡해지는 신경망을 처음부터 구현하고 개발하는 과정을 지원한다.

## 06.05 Data Issues and Leakage

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터 품질(Data Quality)과 데이터 누출(Data Leakage)은 학습의 효과가 모델에 제공되는 정보의 무결성(Integrity)에 의존하기 때문에 신경망 디버깅(Neural Network Debugging)에서 근본적으로 고려해야 하는 사항이다. 순전파(Forward Propagation), 역전파(Backward Propagation), 최적화(Optimization)가 정확하게 구현된 경우에도 결함이 있는 학습 데이터(Defective Training Data)는 수렴(Convergence)을 방해하거나 근본적인 문제를 은폐하는 오해의 소지가 있는 성능 측정값(Performance Measurement)을 생성할 수 있다.

신경망을 처음부터 구현(From Scratch Implementation)할 때 개발자는 데이터 로딩(Data Loading), 전처리(Preprocessing), 데이터셋 분할(Dataset Partitioning), 배치 구성(Batch Construction), 목표값 준비(Target Preparation)를 명시적으로 관리해야 한다. 표준화된 데이터 관리 유틸리티(Data Management Utility)를 제공하는 기존 프레임워크(Framework)와 달리 NumPy 기반의 최소 구현(Minimal Implementation)에서는 이러한 연산을 독립적으로 구성하고 검증해야 한다. 어느 단계에서든 발생하는 오류는 전체 학습 과정(Learning Process)의 신뢰성을 저하시킬 수 있다.

데이터 관련 문제(Data-Related Problem)는 일반적으로 입력 샘플(Input Sample), 목표값(Target Value), 관찰된 학습 동작(Training Behavior) 사이의 관계를 조사함으로써 수학적 구현 오류(Mathematical Implementation Error)와 구분할 수 있다. 예상하지 못한 손실 패턴(Loss Pattern), 일관되지 않은 평가 결과(Evaluation Result), 비정상적으로 높거나 낮은 정확도(Accuracy)는 신경망 아키텍처(Network Architecture)가 아닌 데이터셋(Dataset)에서 비롯될 수 있다. 따라서 디버깅에는 데이터 파이프라인(Data Pipeline)에 대한 체계적인 검사(Systematic Inspection)가 포함되어야 한다.

잘못된 샘플과 레이블의 정렬(Incorrect Sample-Label Alignment)은 지도 학습(Supervised Learning)에서 발생하는 가장 심각한 문제 중 하나이다. 각 입력 샘플은 로딩(Loading), 전처리, 셔플링(Shuffling), 배치 구성(Batching) 과정 전체에서 해당 목표값과의 연관성을 유지해야 한다. 입력 배열(Input Array)과 목표 배열(Target Array)을 독립적으로 셔플링하면 신경망은 잘못된 지도 신호(Incorrect Supervision)를 전달받게 되며, 충분한 표현 용량(Representational Capacity)을 갖추고 있음에도 의미 있는 관계를 발견하지 못할 수 있다.

학습이 시작되기 전에 텐서 형상(Tensor Shape)과 데이터 유형(Data Type)도 검증해야 한다. 분류 레이블(Classification Label)은 손실 함수 구현(Loss Implementation)에 따라 정수 클래스 인덱스(Integer Class Index) 또는 원-핫 인코딩 벡터(One-Hot Encoded Vector)를 요구할 수 있다. 회귀 목표값(Regression Target)은 예측 텐서(Prediction Tensor)와 호환되는 차원(Dimension)을 가져야 한다. 잘못된 형상은 의도하지 않은 브로드캐스팅(Broadcasting)을 유발할 수 있으며, 부적절한 데이터 유형은 절삭(Truncation), 정밀도 손실(Precision Loss), 유효하지 않은 인덱싱 연산(Indexing Operation)을 발생시킬 수 있다.

결측값(Missing Value)과 손상된 관측값(Corrupted Observation)은 학습 파이프라인(Training Pipeline)에 수치적 불안정성(Numerical Instability)을 유입시킬 수 있다. NaN(Not a Number)과 Inf(Infinity)는 불완전한 측정값(Incomplete Measurement), 손상된 파일(Damaged File), 유효하지 않은 수학적 변환(Mathematical Transformation), 전처리 과정에서의 0으로 나누기(Division by Zero)에서 발생할 수 있다. 따라서 신경망에 데이터를 제공하기 전에 원시 입력(Raw Input), 처리된 특징(Processed Feature), 목표값에 대한 명시적인 수치 검증(Explicit Numerical Validation)을 수행해야 한다.

특징 스케일링(Feature Scaling)은 입력값의 크기(Input Magnitude)가 활성화 분포(Activation Distribution)와 기울기 계산(Gradient Computation)에 영향을 미치기 때문에 최적화 동작(Optimization Behavior)에 상당한 영향을 준다. 수치 범위(Numerical Range)가 크게 다른 특징(Feature)은 조건이 좋지 않은 최적화 문제(Poorly Conditioned Optimization Problem)를 생성할 수 있다. 표준화(Standardization)와 정규화(Normalization)는 통계적 매개변수(Statistical Parameter)가 정확하게 계산되고 적절한 데이터셋 분할(Dataset Partition) 전체에 일관되게 적용되는 경우 학습 안정성(Training Stability)을 향상시킬 수 있다.

상수 특징(Constant Feature)이나 거의 일정한 특징(Nearly Constant Feature)은 표준편차(Standard Deviation)가 0이거나 극도로 작을 수 있으므로 표준화 과정에서 특별한 주의가 필요하다. 이러한 값으로 직접 나누면 유효하지 않거나 지나치게 큰 정규화 특징(Normalized Feature)이 생성될 수 있다. 신뢰할 수 있는 전처리 구현(Preprocessing Implementation)은 수치적 실패(Numerical Failure)가 신경망으로 전파되도록 방치하는 대신 이러한 조건을 식별하고 문서화된 처리 전략(Documented Handling Strategy)을 적용해야 한다.

지도 학습은 목표값이 의미 있는 학습 지침(Meaningful Guidance)을 제공한다는 것을 가정하므로 레이블 품질(Label Quality) 역시 중요하다. 잘못된 어노테이션(Incorrect Annotation), 일관되지 않은 클래스 정의(Class Definition), 모호한 관측값(Ambiguous Observation), 상충하는 레이블(Contradictory Label)은 달성 가능한 성능(Achievable Performance)을 제한할 수 있다. 비정상적으로 높은 손실과 관련된 샘플을 조사하면 모델 용량(Model Capacity)의 부족이나 비효율적인 최적화 문제로 잘못 해석될 수 있는 어노테이션 문제(Annotation Issue)를 식별하는 데 도움이 된다.

클래스 불균형(Class Imbalance)은 특정 범주(Category)가 다른 범주보다 훨씬 빈번하게 나타날 때 오해의 소지가 있는 학습 동작을 생성할 수 있다. 분류 신경망(Classification Network)은 다수 클래스(Majority Class)를 선호함으로써 높은 전체 정확도(Overall Accuracy)를 달성하면서도 소수 클래스(Minority Class)에 대해서는 낮은 성능을 나타낼 수 있다. 클래스 분포(Class Distribution)를 조사하고 클래스별 평가 지표(Class-Specific Evaluation Metric)를 계산하면 겉으로 나타나는 학습 성공이 의미 있는 예측 능력(Predictive Capability)을 반영하는지 판단하는 데 도움이 된다.

데이터 누출(Data Leakage)은 학습 또는 예측 과정에서 사용할 수 없어야 하는 정보가 모델이나 모델 개발 과정(Model Development Process)에 접근 가능한 상태가 될 때 발생한다. 이러한 정보는 실제 일반화(Generalization)를 달성하지 않고도 측정된 성능(Measured Performance)을 인위적으로 향상시킬 수 있다. 데이터 누출은 근본적인 신경망 구현이 정확한 것처럼 보이는 상태에서 설득력 있는 평가 결과를 생성하는 경우가 많기 때문에 특히 위험하다.

데이터 누출을 방지하기 위한 기본적인 요구사항은 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset) 사이의 명확한 분리(Separation)를 유지하는 것이다. 학습 데이터셋은 모델 매개변수(Model Parameter)를 추정하는 데 사용되며, 검증 데이터셋은 모델 선택(Model Selection)과 하이퍼파라미터 조정(Hyperparameter Adjustment)을 지원한다. 테스트 데이터셋은 이러한 개발 의사결정(Development Decision)으로부터 독립적인 상태를 유지하고 이전에 관찰되지 않은 데이터(Unseen Observation)에 대한 최종적인 성능 추정값(Performance Estimate)을 제공해야 한다.

전처리 누출(Preprocessing Leakage)은 검증 또는 테스트 샘플(Test Sample)의 통계적 정보(Statistical Information)가 학습 과정에 적용되는 변환에 영향을 미칠 때 발생한다. 데이터셋을 분할하기 전에 전체 데이터셋(Complete Dataset)을 사용하여 정규화 평균(Normalization Mean)과 표준편차를 계산하면 별도로 보류된 관측값(Held-Out Observation)의 정보가 학습 파이프라인에 유입될 수 있다. 따라서 전처리 매개변수(Preprocessing Parameter)는 학습 데이터만을 사용하여 적합(Fitting)시킨 후 다른 데이터셋 분할에 적용해야 한다.

동일한 원칙은 결측값 대치(Missing-Value Imputation), 특징 선택(Feature Selection), 차원 축소(Dimensionality Reduction), 기타 데이터 의존적 변환(Data-Dependent Transformation)에도 적용된다. 전체 데이터셋을 사용하여 대체값(Replacement Value)을 계산하거나, 유용한 정보를 포함하는 특징(Informative Feature)을 선택하거나, 주성분 분석(Principal Component Analysis, PCA)을 적합시키면 평가 독립성(Evaluation Independence)이 손상될 수 있다. 통계적 정보를 학습하는 모든 변환은 평가 프로토콜(Evaluation Protocol)에 의해 설정된 경계(Boundary)를 준수해야 한다.

중복 샘플(Duplicate Sample)은 데이터 누출을 발생시키는 또 다른 일반적인 원인이다. 동일한 관측값(Identical Observation)이 학습 데이터셋과 평가 데이터셋(Evaluation Dataset)에 모두 포함되면 모델은 성능 측정 과정에서 이전에 학습한 예제를 다시 접하게 된다. 유사 중복 샘플(Near-Duplicate Sample)도 비슷한 문제를 발생시킬 수 있으며, 특히 여러 관측값이 거의 동일한 정보를 포함할 수 있는 이미지 인식(Image Recognition), 문서 분류(Document Classification), 센서 기반 응용 분야(Sensor-Based Application)에서 이러한 문제가 두드러진다.

그룹 기반 누출(Group-Based Leakage)은 서로 관련된 관측값(Related Observation)이 서로 다른 데이터셋 분할에 배치될 때 발생한다. 동일한 개인(Individual), 물리적 객체(Physical Object), 기록 세션(Recording Session), 산업 생산 배치(Industrial Production Batch)에서 생성된 샘플은 고유한 특성(Distinctive Characteristic)을 공유할 수 있다. 따라서 무작위 샘플 수준 분할(Random Sample-Level Partitioning)은 일반화 성능을 과대평가할 수 있으며, 그룹 인식 분할(Group-Aware Partitioning)은 실제로 독립적인 개체(Independent Entity)에 대한 성능을 평가하는 데 도움이 된다.

시간적 누출(Temporal Leakage)은 시계열 예측(Time-Series Prediction)과 순차 학습 과제(Sequential Learning Task)에서 특히 중요하다. 시간에 따라 수집된 관측값을 무작위로 분할하면 미래 정보(Future Information)가 이전 사건에 대한 예측에 영향을 미칠 수 있다. 시간순 분할(Chronological Partitioning)과 신중하게 정의된 관측 구간(Observation Window)은 각 예측이 의도된 예측 시점(Prediction Time)에 실제로 사용할 수 있었던 정보만을 활용하도록 보장하는 데 도움이 된다.

목표값 누출(Target Leakage)은 입력 특징(Input Feature)이 신경망이 예측해야 하는 값을 직접적 또는 간접적으로 드러낼 때 발생한다. 목표 사건(Target Event) 이후에 생성된 특징, 최종 결과(Final Outcome)로부터 파생된 측정값, 인코딩된 목표값 식별자(Encoded Target Identifier)는 의도하지 않은 지름길(Unintended Shortcut)을 제공할 수 있다. 이러한 정보를 사용하여 학습된 모델은 평가 과정에서 예외적으로 높은 성능을 나타낼 수 있지만, 현실적인 운영 조건(Realistic Operating Condition)에서는 실패할 수 있다.

데이터 증강(Data Augmentation) 역시 동일한 원본 관측값(Original Observation)에서 변환된 샘플들이 통계적으로 관련되어 있으므로 데이터셋 경계(Dataset Boundary)를 준수해야 한다. 데이터셋을 분할하기 전에 증강 샘플(Augmented Sample)을 생성하면 단일 관측값에서 파생된 여러 변형(Variation)이 학습 데이터셋과 평가 데이터셋에 분산될 수 있다. 원본 샘플을 먼저 분할한 후 학습 데이터에 증강을 적용하면 이러한 형태의 정보 누출(Information Leakage)을 감소시킬 수 있다.

배치 구성은 데이터 관련 구현 오류(Data-Related Implementation Error)가 발생할 수 있는 추가적인 가능성을 제공한다. 잘못된 인덱싱(Incorrect Indexing), 일관되지 않은 셔플링(Inconsistent Shuffling), 중복된 배치 항목(Duplicated Batch Entry), 의도하지 않은 샘플 누락(Unintended Sample Omission)은 유효 학습 분포(Effective Training Distribution)를 변화시킬 수 있다. 사용자 정의 데이터 로더(Custom Data Loader)는 각각의 의도된 샘플이 설정된 샘플링 전략(Sampling Strategy)에 따라 처리되고 해당 목표값과 정확하게 연결된 상태를 유지하는지 검증하기 위해 테스트되어야 한다.

특정 평가 프로토콜이 확률적 연산(Stochastic Operation)을 의도적으로 요구하지 않는 한, 평가 데이터(Evaluation Data)는 일반적으로 결정론적 변환(Deterministic Transformation)을 사용하여 처리해야 한다. 검증 과정에서의 무작위 데이터 증강(Random Augmentation)은 불필요한 측정 변동성(Measurement Variability)을 유발하고 학습 실험(Training Experiment) 사이의 비교를 복잡하게 만들 수 있다. 일관된 평가 전처리(Evaluation Preprocessing)는 측정된 성능의 변화를 실제 모델 개선(Model Improvement)에 더욱 명확하게 귀속시킬 수 있도록 한다.

학습 모드(Training Mode)와 평가 모드(Evaluation Mode)의 구분 역시 데이터 무결성(Data Integrity)과 관련된다. 배치 정규화(Batch Normalization)는 일반적인 평가 과정에서 검증 또는 테스트 관측값(Test Observation)을 사용하여 누적 통계값(Running Statistics)을 갱신해서는 안 된다. 별도로 보류된 데이터(Held-Out Data)가 이러한 통계값을 변경하도록 허용하면 모델 상태(Model State)에 해당 정보가 유입되어 이후의 성능 측정(Performance Measurement)의 독립성이 손상될 수 있다.

모델 아키텍처(Model Architecture)나 하이퍼파라미터(Hyperparameter)를 조정하는 과정에서 테스트 결과(Test Result)를 반복적으로 조사하는 것은 또 다른 형태의 평가 오염(Evaluation Contamination)을 발생시킨다. 테스트 샘플이 기울기 계산에 직접적으로 참여하지 않더라도 측정된 성능은 개발 의사결정에 영향을 미칠 수 있다. 시간이 지남에 따라 선택된 구성(Selected Configuration)이 테스트 데이터셋에 간접적으로 최적화될 수 있으며, 결과적으로 독립적인 성능 추정값으로서의 신뢰성(Reliability)이 감소한다.

따라서 예상하지 못할 정도로 높은 검증 정확도(Validation Accuracy)나 극도로 낮은 평가 손실(Evaluation Loss)은 성공적인 학습의 증거로 자동 해석하기보다는 추가적으로 조사해야 한다. 개발자는 데이터셋 중복(Dataset Overlap), 특징의 출처(Feature Provenance), 목표값 인코딩(Target Encoding), 전처리 통계(Preprocessing Statistics), 분할 로직(Partitioning Logic)을 조사해야 한다. 의심스러운 결과를 더욱 단순한 기준 모델(Baseline Model)과 비교하면 해당 학습 과제에 의도하지 않은 예측 지름길(Predictive Shortcut)이 포함되어 있는지 확인할 수 있다.

유용한 디버깅 기법(Debugging Technique) 중 하나는 원본 입력 샘플을 유지하면서 학습 레이블(Training Label)을 무작위로 순열화(Random Permutation)하는 것이다. 적절하게 분리된 평가 프로토콜하에서 무작위화된 레이블(Randomized Label)을 사용하여 학습된 모델은 일반적으로 적절한 우연 수준 기준선(Chance-Level Baseline)을 넘어서는 일반화 성능을 달성하지 못해야 한다. 이러한 조건에서 비정상적으로 높은 평가 성능(Evaluation Performance)이 나타난다면 정보 누출이나 평가 구현(Evaluation Implementation)의 결함이 존재할 가능성이 있다.

데이터셋 무결성 검사(Dataset Integrity Check)는 신경망 프레임워크의 재사용 가능한 구성요소(Reusable Component)로 구현되어야 한다. 이러한 검사는 샘플 개수(Sample Count), 텐서 차원(Tensor Dimension), 레이블 범위(Label Range), 수치적 유효성(Numerical Validity), 클래스 분포, 분할 중복(Partition Overlap)을 검증할 수 있다. 고유 샘플 식별자(Unique Sample Identifier)와 콘텐츠 해시(Content Hash)는 중복 탐지(Duplicate Detection)를 지원할 수 있으며, 그룹 식별자(Group Identifier)와 타임스탬프(Timestamp)는 응용 분야별 분할 요구사항(Application-Specific Partitioning Requirement)을 검증하는 데 도움이 된다.

재현성(Reproducibility)은 데이터 관련 학습 실패(Data-Related Training Failure)를 조사하는 데 필수적이다. 데이터셋 버전(Dataset Version), 분할 인덱스(Partition Index), 전처리 매개변수, 난수 시드(Random Seed), 증강 구성(Augmentation Configuration), 배치 순서(Batch Ordering)를 기록해야 한다. 이러한 정보를 보존하면 개발자는 실패 또는 의심스러운 평가 결과가 발생한 정확한 조건을 재구성하고 대안적인 데이터 준비 전략(Data Preparation Strategy)을 체계적으로 비교할 수 있다.

궁극적으로 데이터 문제와 데이터 누출은 모델 구현과 무관한 외부적인 문제(External Concern)가 아니라 신경망 디버깅의 필수적인 구성요소(Integral Component)로 다루어져야 한다. 신뢰할 수 있는 학습(Reliable Learning)을 위해서는 정확한 지도 신호(Accurate Supervision), 유효한 수치 입력(Valid Numerical Input), 일관된 전처리(Consistent Preprocessing), 독립적인 평가 데이터셋(Independent Evaluation Dataset), 투명한 데이터 관리(Transparent Data Management)가 필요하다. 이러한 보호 장치(Safeguard)를 확립하면 측정된 개선 효과(Measured Improvement)가 데이터 파이프라인의 결함이 아닌 실제 학습(Genuine Learning)을 반영하도록 보장할 수 있다.

## 06.06 Overfitting and Underfitting

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

과적합(Overfitting)과 과소적합(Underfitting)은 모델 용량(Model Capacity), 학습 데이터(Training Data), 최적화(Optimization) 사이의 관계가 적절하게 균형을 이루지 못할 때 발생하는 신경망 학습(Neural Network Training)의 두 가지 근본적인 문제이다. 신경망이 모든 수학적 연산(Mathematical Operation)을 정확하게 수행하더라도 지나치게 특정한 패턴을 학습하거나 의미 있는 관계를 포착하지 못하기 때문에 예측 성능(Predictive Performance)이 만족스럽지 않은 상태로 유지될 수 있다.

신경망을 처음부터 구현(From Scratch Implementation)할 때 개발자는 이러한 학습 문제(Learning Problem)를 계산상의 결함(Computational Defect)과 구분하기 위한 명시적인 메커니즘(Explicit Mechanism)을 확립해야 한다. NumPy 기반의 최소 프레임워크(Minimal Framework)는 검증 절차(Validation Procedure), 규제 메커니즘(Regularization Mechanism), 진단 유틸리티(Diagnostic Utility)를 자동으로 제공하지 않을 수 있다. 따라서 개발자는 신뢰할 수 있는 평가 과정(Evaluation Process)을 구성하고 여러 상호 보완적인 측정값(Complementary Measurement)을 사용하여 학습 동작(Training Behavior)을 해석해야 한다.

과적합은 신경망이 학습 데이터셋(Training Dataset)에 지나치게 특화된 패턴을 학습하여 이전에 관찰되지 않은 데이터(Unseen Observation)에 효과적으로 일반화(Generalization)하지 못할 때 발생한다. 모델은 의미 있는 관계(Meaningful Relationship)와 함께 무작위 잡음(Random Noise), 우연한 상관관계(Incidental Correlation), 데이터셋 고유 특성(Dataset-Specific Characteristic)을 포착할 수 있다. 결과적으로 학습 성능(Training Performance)은 점차 향상되는 반면 독립적인 평가 데이터(Independent Evaluation Data)에 대한 성능은 제한적인 상태로 유지되거나 저하된다.

과소적합은 신경망이 사용 가능한 학습 데이터에 포함된 중요한 관계를 포착하지 못할 때 발생한다. 이러한 상태는 불충분한 표현 용량(Insufficient Representational Capacity), 부적절한 아키텍처 선택(Architectural Choice), 과도한 규제(Excessive Regularization), 비효율적인 최적화(Ineffective Optimization)로 인해 발생할 수 있다. 과소적합된 모델(Underfitted Model)은 근본적인 문제에 대한 적절한 표현(Representation)을 학습하지 못했기 때문에 일반적으로 학습 데이터셋과 검증 데이터셋(Validation Dataset) 모두에서 만족스럽지 않은 성능을 나타낸다.

과적합과 과소적합의 구분은 일반화(Generalization)의 개념과 밀접하게 관련되어 있다. 성공적인 신경망은 학습 과정에서 접한 특정 관측값(Observation)을 넘어 지속적으로 유용한 표현을 학습해야 한다. 학습 손실(Training Loss)을 최소화하는 것만으로는 이러한 능력이 보장되지 않는다. 이는 최적화 목적 함수(Optimization Objective)가 발생 가능한 모든 관측값의 전체 모집단(Population)이 아니라 현재 사용 가능한 샘플(Sample)에 대한 성능을 측정하기 때문이다.

편향-분산 상충관계(Bias-Variance Trade-Off)는 이러한 학습 동작을 이해하기 위한 개념적 프레임워크(Conceptual Framework)를 제공한다. 높은 편향(High Bias)은 일반적으로 제한적인 가정(Restrictive Assumption)을 적용하고 복잡한 관계(Complex Relationship)를 표현하지 못하는 모델과 관련된다. 높은 분산(High Variance)은 학습 데이터의 변화에 예측값(Prediction)이 지나치게 민감한 모델을 설명한다. 과소적합과 과적합은 각각 이러한 상태와 관련되는 경우가 많지만, 현대 신경망(Modern Neural Network)에서는 그 관계가 더욱 복잡할 수 있다.

모델 용량은 신경망이 서로 다른 함수(Function)와 관계(Relationship)를 표현할 수 있는 능력을 의미한다. 계층(Layer), 뉴런(Neuron), 학습 가능한 매개변수(Trainable Parameter)의 개수를 증가시키면 일반적으로 잠재적인 표현 용량(Potential Representational Capacity)이 확장된다. 그러나 더 큰 용량이 자동으로 더 나은 일반화 성능을 생성하는 것은 아니며, 특히 사용 가능한 학습 데이터가 불충분하거나 잡음을 포함하거나 의도된 응용 분야(Application Domain)를 충분히 대표하지 못하는 경우에는 더욱 그러하다.

학습 및 검증 손실 곡선(Training and Validation Loss Curve)은 과적합과 과소적합을 식별하기 위한 필수적인 진단 정보(Diagnostic Information)를 제공한다. 연속적인 에포크(Epoch) 전체에서 두 측정값을 기록하면 개발자는 학습 성능의 개선이 이전에 관찰되지 않은 검증 샘플(Validation Sample)에 대한 성능 개선과 일치하는지 조사할 수 있다. 이러한 곡선 사이의 관계는 일반적으로 각각의 측정값을 독립적으로 고려하는 것보다 더욱 유용한 정보를 제공한다.

전형적인 과적합 패턴(Overfitting Pattern)은 학습 손실이 지속적으로 감소하는 반면 검증 손실(Validation Loss)이 최솟값(Minimum Value)에 도달한 이후 증가할 때 나타난다. 이러한 괴리(Divergence)는 추가적인 최적화가 학습 관측값에 대한 모델의 적합도(Model Fit)를 향상시키지만 일반화 성능은 개선하지 못한다는 것을 나타낸다. 그러나 검증 측정값에는 통계적 변동성(Statistical Variability)이 포함될 수 있으므로 개별적인 변동(Isolated Fluctuation)을 결정적인 증거(Definitive Evidence)로 해석해서는 안 된다.

과소적합은 학습 과정 전체에서 학습 손실 곡선과 검증 손실 곡선이 상대적으로 높은 상태로 유지되는 현상을 나타내는 경우가 많다. 두 곡선은 초기에는 감소하다가 만족스럽지 않은 정체 구간(Plateau)에 도달할 수 있다. 그럼에도 불구하고 이러한 패턴이 반드시 불충분한 모델 용량을 의미하는 것은 아니다. 잘못된 기울기(Incorrect Gradient), 부적절한 학습률(Learning Rate), 결함이 있는 학습 데이터(Defective Training Data) 역시 별도의 조사가 필요한 유사한 증상을 생성할 수 있기 때문이다.

일반화 격차(Generalization Gap)는 학습 데이터와 독립적인 평가 데이터에 대한 모델 성능 사이의 차이를 나타낸다. 큰 일반화 격차는 과적합을 나타낼 수 있으며, 두 데이터셋 모두에서 낮은 성능과 함께 나타나는 작은 일반화 격차는 과소적합을 의미할 수 있다. 이러한 격차를 해석할 때는 평가 지표(Evaluation Metric), 데이터셋 특성(Dataset Characteristic), 학습 절차(Training Procedure)와 평가 절차(Evaluation Procedure) 사이의 차이를 고려해야 한다.

신뢰할 수 있는 진단(Reliable Diagnosis)을 위해서는 학습 데이터셋과 검증 데이터셋 사이에서 비교 가능한 측정값(Comparable Measurement)이 필요하다. 학습 손실에는 규제 페널티(Regularization Penalty)가 포함될 수 있으며, 드롭아웃(Dropout)과 데이터 증강(Data Augmentation)이 활성화된 상태에서 계산될 수도 있다. 검증 손실에는 이러한 효과가 제외될 수 있다. 상당히 다른 계산 조건(Computational Condition)에서 얻어진 측정값을 비교하면 신경망의 실제 일반화 동작(Generalization Behavior)에 대해 잘못된 결론을 도출할 수 있다.

데이터의 양(Data Quantity)과 다양성(Data Diversity)은 과적합이 발생할 가능성에 상당한 영향을 미친다. 충분한 표현 용량을 갖춘 신경망은 전이 가능한 패턴(Transferable Pattern)을 학습하는 대신 소규모 학습 샘플 집합을 암기(Memorization)할 수 있다. 독립적이고 대표성 있는 관측값(Representative Observation)의 개수를 증가시키면 일반화 성능을 향상시킬 수 있지만, 단순히 중복된 샘플(Duplicate Sample)이나 높은 상관관계를 갖는 샘플(Highly Correlated Sample)을 추가하는 것은 제한적인 추가 정보만을 제공할 수 있다.

낮은 일반화 성능(Poor Generalization)을 조사할 때는 데이터 품질(Data Quality)도 고려해야 한다. 잘못된 레이블(Incorrect Label), 일관되지 않은 전처리(Inconsistent Preprocessing), 대표성이 부족한 샘플링(Unrepresentative Sampling), 학습 데이터셋과 검증 데이터셋 사이의 분포 차이(Distribution Difference)는 성능 측정값(Performance Measurement)을 왜곡할 수 있다. 따라서 상당한 일반화 격차는 과도한 모델 복잡성(Model Complexity)만이 아니라 데이터셋 구성(Dataset Construction)의 문제를 반영할 수도 있다.

데이터 누출(Data Leakage)은 평가 데이터셋에 학습 과정에서 이미 접근할 수 있었던 정보가 포함되도록 함으로써 과적합을 은폐할 수 있다. 중복된 관측값(Duplicated Observation), 공유된 전처리 통계(Shared Preprocessing Statistics), 부적절한 데이터셋 분할(Dataset Partitioning)은 검증 성능(Validation Performance)을 인위적으로 향상시킬 수 있다. 모델이 성공적으로 일반화한다고 결론짓기 전에 개발자는 평가 데이터가 학습 및 모델 선택 과정(Model Selection Process)으로부터 독립적인 상태를 유지하는지 검증해야 한다.

규제(Regularization)는 신경망이 지나치게 특화된 표현(Overly Specialized Representation)을 형성하는 것을 억제하기 위한 추가적인 제약조건(Additional Constraint)을 도입한다. 이러한 제약조건은 매개변수 크기(Parameter Magnitude)를 제한하거나, 개별 특징(Individual Feature)에 대한 의존성을 감소시키거나, 학습 과정에 통제된 무작위성(Controlled Randomness)을 도입함으로써 일반화 성능을 향상시킬 수 있다. 그러나 지나치게 강한 규제는 학습 용량(Learning Capacity)을 제한하여 과적합 문제를 과소적합 문제로 변화시킬 수 있다.

L2 규제(L2 Regularization)는 모델 매개변수(Model Parameter) 크기의 제곱에 페널티(Penalty)를 부과하고 더 작은 가중치(Weight)를 갖는 해(Solution)를 유도한다. 사용자 정의 구현(Custom Implementation)에서는 규제 기여분(Regularization Contribution)이 목적 함수(Objective Function)와 이에 대응하는 기울기에 일관되게 포함되어야 한다. 잘못된 페널티 스케일링(Penalty Scaling)이나 중복된 규제 항(Regularization Term)은 과도한 매개변수 억제(Parameter Suppression)를 발생시키고 효과적인 학습을 방해할 수 있다.

L1 규제(L1 Regularization)는 매개변수의 절댓값(Absolute Value)에 페널티를 부과하며 희소한 매개변수 구성(Sparse Parameter Configuration)을 유도할 수 있다. 이를 구현하려면 0에서의 미분 불가능 지점(Nondifferentiable Point)을 적절하게 처리해야 하며, 일반적으로 선택된 부분 기울기(Subgradient)를 사용한다. 희소성(Sparsity)은 특정 모델의 성능을 향상시킬 수 있지만, 과도한 L1 규제는 유용한 연결(Useful Connection)을 제거하고 중요한 관계를 표현하는 신경망의 능력을 감소시킬 수 있다.

드롭아웃은 학습 과정에서 선택된 활성화값(Activation Value)을 무작위로 비활성화함으로써 특정 뉴런에 대한 의존성을 감소시킨다. 정확한 구현을 위해서는 무작위 마스크(Random Mask), 활성화 스케일링(Activation Scaling), 학습 모드(Training Mode)와 평가 모드(Evaluation Mode)의 구분을 관리해야 한다. 일반적인 평가 과정에서 드롭아웃을 적용하거나 지나치게 높은 드롭아웃 확률(Dropout Probability)을 사용하면 성능 측정값이 왜곡되고 과소적합과 유사한 증상이 발생할 수 있다.

조기 종료(Early Stopping)는 학습 과정 전체에서 검증 성능을 모니터링함으로써 과적합을 제한하기 위한 실용적인 메커니즘(Practical Mechanism)을 제공한다. 선택된 검증 지표(Validation Metric)가 사전에 정의된 에포크 수 동안 개선되지 않으면 학습을 종료하고 기록된 최적의 모델 매개변수(Best Model Parameter)를 복원할 수 있다. 종료 기준(Stopping Criterion)은 일시적인 성능 저하(Temporary Performance Degradation)에 즉시 반응하기보다는 일반적인 측정 변동(Measurement Fluctuation)을 고려해야 한다.

데이터 증강은 기존 학습 관측값의 의미 있는 변형(Meaningful Variation)을 신경망에 제공함으로써 일반화 성능을 향상시킬 수 있다. 변환(Transformation)은 각 샘플과 해당 목표 레이블(Target Label) 사이의 의미적 관계(Semantic Relationship)를 보존해야 한다. 지나치게 공격적이거나 부적절한 데이터 증강은 중요한 정보를 손상시키고 일관되지 않은 지도 신호(Inconsistent Supervision)를 유입시켜 원본 데이터셋(Original Dataset)에 학습 가능한 패턴이 포함된 경우에도 과소적합을 유발할 수 있다.

모델 복잡성 감소(Model Complexity Reduction)는 지속적인 과적합(Persistent Overfitting)에 대응하기 위한 또 다른 방법이다. 불필요한 계층을 제거하거나, 은닉 차원(Hidden Dimension)을 감소시키거나, 매개변수 개수(Parameter Count)를 제한하면 데이터셋 고유의 세부 특성을 암기하는 능력이 감소할 수 있다. 그러나 과도한 축소는 의도된 학습 문제(Learning Problem)를 해결하는 데 필요한 표현 용량을 제거할 수 있으므로 아키텍처 단순화(Architectural Simplification)는 통제된 실험(Controlled Experiment)을 기반으로 수행해야 한다.

과소적합을 해결하려면 추가적인 뉴런, 계층 또는 더욱 적합한 비선형 변환(Nonlinear Transformation)을 통해 모델 용량을 증가시켜야 할 수 있다. 아키텍처를 확장하기 전에 개발자는 기존 신경망이 정확하게 최적화되고 있는지 검증해야 한다. 더 큰 모델은 잘못된 역전파(Incorrect Backward Propagation), 연결이 단절된 매개변수(Disconnected Parameter), 부적절한 손실 함수 구현(Loss Function Implementation)을 신뢰할 수 있는 방식으로 보상할 수 없다.

불충분한 학습 기간(Insufficient Training Duration)은 신경망이 최적화 과정을 완료하지 못한 경우 겉보기 과소적합(Apparent Underfitting)을 발생시킬 수 있다. 모델이 의미 있는 기울기(Meaningful Gradient)를 지속적으로 전달받고 있다면 학습 기간을 연장하여 학습 성능과 검증 성능을 모두 향상시킬 수 있다. 조기 수렴(Premature Convergence)이나 지나치게 작은 매개변수 갱신(Parameter Update)은 사용 가능한 모델 용량이 효과적으로 활용되는 것을 방해할 수 있으므로 학습률 스케줄(Learning Rate Schedule)과 최적화 알고리즘 설정(Optimizer Setting)도 조사해야 한다.

작은 데이터셋(Small Dataset)에 의도적으로 과적합(Deliberate Overfitting)시키는 것은 신경망을 처음부터 구현할 때 유용한 디버깅 기법(Debugging Technique)을 제공한다. 충분한 표현력을 갖춘 신경망(Sufficiently Expressive Neural Network)은 일반적으로 소규모의 일관된 샘플 집합(Consistent Sample Collection)에 대해 매우 낮은 학습 손실을 달성할 수 있어야 한다. 이러한 실험 과정에서 규제와 데이터 증강을 일시적으로 비활성화하면 기본 계산 및 최적화 파이프라인(Computational and Optimization Pipeline)이 정확하게 동작하는지 판단하는 데 도움이 된다.

서로 다른 학습 데이터셋 크기(Training Dataset Size)를 사용하여 구성된 학습 곡선(Learning Curve)은 일반화 동작에 대한 추가적인 통찰(Insight)을 제공한다. 더 많은 대표성 있는 샘플을 도입함에 따라 검증 성능이 상당히 향상된다면 불충분한 데이터(Insufficient Data)가 과적합에 기여하고 있을 수 있다. 데이터셋 크기가 증가하는 상황에서도 학습 성능과 검증 성능이 모두 낮은 상태로 유지된다면 모델 용량, 특징 품질(Feature Quality), 최적화 효과(Optimization Effectiveness)에 대한 추가적인 조사가 필요할 수 있다.

과적합과 과소적합에 대한 교정 전략(Corrective Strategy)을 선택할 때 통제된 실험은 필수적이다. 개발자는 데이터셋 분할, 초기화 조건(Initialization Condition), 기타 학습 설정(Training Setting)을 유지하면서 개별 요인(Individual Factor)을 수정해야 한다. 손실 곡선(Loss Curve), 평가 지표, 매개변수 통계(Parameter Statistics), 구성 변경사항(Configuration Change)을 기록하면 의미 있는 비교(Meaningful Comparison)가 가능해지며 관련 없는 수정사항이 실제 개선 원인(Actual Cause of Improvement)을 불명확하게 만드는 것을 방지할 수 있다.

궁극적으로 과적합과 과소적합에 대한 디버깅(Overfitting and Underfitting Debugging)은 학습 손실을 최소화하는 능력과 효과적으로 일반화하는 능력을 구분하는 것을 요구한다. 적절한 모델 용량(Appropriate Model Capacity), 신뢰할 수 있는 평가 절차(Reliable Evaluation Procedure), 대표성 있는 학습 데이터(Representative Training Data), 신중하게 구성된 규제(Carefully Configured Regularization), 정확한 최적화(Correct Optimization)는 함께 정상적으로 동작해야 한다. 이러한 실천 방법은 의미 있고 전이 가능한 표현(Meaningful and Transferable Representation)을 학습하는 신경망을 처음부터 개발하기 위한 체계적인 기반(Systematic Foundation)을 확립한다.

## 06.07 Visualization of Activations [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

활성화 시각화(Activation Visualization)는 개발자가 순전파(Forward Propagation) 과정에서 신경망의 내부 동작(Internal Behavior)을 조사할 수 있도록 하는 필수적인 디버깅 기법(Debugging Technique)이다. 손실값(Loss Value)과 평가 지표(Evaluation Metric)는 모델의 전반적인 성능을 설명하지만 개별 계층(Layer)에 대한 제한적인 정보만을 제공한다. 활성화값(Activation Value)을 조사하면 입력 정보(Input Information)가 신경망 전체에서 어떻게 변환되고, 보존되고, 증폭되거나 억제되는지 파악할 수 있다.

신경망을 처음부터 구현(From Scratch Implementation)할 때 활성화 시각화를 위해서는 중간 계산 결과(Intermediate Computational Result)에 접근하기 위한 명시적인 메커니즘(Explicit Mechanism)이 필요하다. NumPy 기반의 최소 프레임워크(Minimal Framework)는 자동 검사 유틸리티(Automatic Inspection Utility)나 시각화 인터페이스(Visualization Interface)를 제공하지 않을 수 있다. 따라서 개발자는 신경망의 정상적인 실행을 방해하지 않으면서 계층 출력(Layer Output)을 수집하고, 활성화 통계(Activation Statistics)를 구성하며, 내부 표현(Internal Representation)을 조사하는 방법을 확립해야 한다.

활성화(Activation)는 뉴런(Neuron)이나 계산 계층(Computational Layer)이 입력에 반응하여 생성하는 출력을 나타낸다. 선형 계층(Linear Layer)에서 초기 변환(Initial Transformation)은 사전 활성화값(Pre-Activation Value)을 생성하며, 이러한 값은 이후 비선형 활성화 함수(Nonlinear Activation Function)를 통과할 수 있다. 사전 활성화값과 사후 활성화값(Post-Activation Value)을 모두 조사하는 것은 두 값의 차이를 통해 비선형 변환(Nonlinear Transformation)이 정보 전파(Information Propagation)에 미치는 영향을 파악할 수 있기 때문에 중요하다.

활성화 분포(Activation Distribution)는 중간 표현(Intermediate Representation)의 수치적 특성(Numerical Characteristic)에 관한 유용한 정보를 제공한다. 평균(Mean), 표준편차(Standard Deviation), 분산(Variance), 최솟값(Minimum), 최댓값(Maximum), 선택된 백분위수(Percentile)와 같은 통계적 측정값(Statistical Measurement)은 각 계층의 동작 특성을 파악하는 데 도움이 된다. 연속적인 계층 사이에서 이러한 측정값을 비교하면 신경망의 최종 출력(Final Output)만을 조사할 때는 확인할 수 없는 체계적인 변화(Systematic Change)를 발견할 수 있다.

히스토그램(Histogram)은 개별 계층 내부의 활성화값 분포를 조사하기 위해 일반적으로 사용된다. 히스토그램은 사전에 정의된 수치 구간(Numerical Interval)에서 활성화값이 얼마나 빈번하게 발생하는지를 요약한다. 0 주변에 집중된 값, 비정상적으로 넓은 분포(Broad Distribution), 비대칭 패턴(Asymmetric Pattern), 극단적인 이상치(Extreme Outlier)는 초기화(Initialization), 활성화 함수(Activation Function), 정규화(Normalization), 입력 전처리(Input Preprocessing)와 관련된 문제를 나타낼 수 있다.

활성화 시각화는 첫 번째 최적화 단계(Optimization Step) 이전부터 시작해야 한다. 초기 활성화 분포(Initial Activation Distribution)는 신경망 아키텍처(Network Architecture), 가중치 초기화(Weight Initialization), 편향 초기화(Bias Initialization), 입력 특성(Input Characteristic)의 복합적인 영향을 반영하기 때문이다. 대표적인 배치(Representative Batch)를 학습되지 않은 신경망(Untrained Neural Network)에 전달하면 이후 학습 과정에서 발생하는 변화를 평가하기 위한 진단 기준선(Diagnostic Baseline)을 확립할 수 있다.

중요한 진단 목표(Diagnostic Objective) 중 하나는 활성화 포화(Activation Saturation)를 식별하는 것이다. 시그모이드(Sigmoid)와 쌍곡 탄젠트(Hyperbolic Tangent, tanh) 함수는 입력값의 크기(Input Magnitude)가 지나치게 커질 때 포화되어 출력값이 한계값(Limiting Value)에 접근하게 된다. 계층의 상당 부분이 포화 영역(Saturated Region)에서 동작하면 미분값(Derivative)이 작아져 기울기 전파(Gradient Propagation)를 제한하고 학습 과정(Learning Process)을 지연시킬 수 있다.

시그모이드 활성화 함수(Sigmoid Activation Function)의 경우 0 또는 1에 가까운 출력값이 집중적으로 나타나는 현상은 과도한 포화(Excessive Saturation)를 나타낼 수 있다. 쌍곡 탄젠트 함수의 경우에도 출력값이 -1 또는 +1 주변에 집중될 때 유사한 문제가 나타난다. 이에 대응하는 사전 활성화 분포(Pre-Activation Distribution)를 조사하면 포화가 과도한 가중치 크기(Weight Magnitude), 부적절한 편향값(Bias Value), 잘못 스케일링된 입력 특징(Input Feature)에서 비롯되었는지 판단하는 데 도움이 된다.

정류 선형 유닛(ReLU, Rectified Linear Unit) 활성화 함수는 음의 사전 활성화값(Negative Pre-Activation Value)을 0으로 변환하므로 다른 유형의 진단 고려사항(Diagnostic Consideration)을 도입한다. 0의 활성화값(Zero-Valued Activation)은 ReLU 신경망의 정상적인 특성이지만, 비활성 뉴런(Inactive Neuron)의 비율이 지나치게 높으면 초기화 또는 최적화에 문제가 있음을 나타낼 수 있다. 영 활성화(Zero Activation)의 발생 빈도를 모니터링하면 예상된 희소성(Expected Sparsity)과 잠재적으로 유해한 비활성 상태(Harmful Inactivity)를 구분하는 데 도움이 된다.

죽은 ReLU 문제(Dying ReLU Problem)는 개별 뉴런이 관련 학습 샘플(Training Sample) 전체에서 지속적으로 0 이하의 사전 활성화값(Nonpositive Pre-Activation Value)을 생성할 때 발생한다. 이러한 뉴런은 일반적인 ReLU 미분 규칙(ReLU Derivative)에 따라 0의 국소 기울기(Local Gradient)를 전달받으며 장기간 비활성 상태로 유지될 수 있다. 여러 배치(Batch)와 에포크(Epoch)에 걸친 활성화 모니터링(Activation Monitoring)은 지속적으로 비활성화된 뉴런(Persistently Inactive Neuron)과 일시적으로 비활성화된 뉴런(Temporarily Inactive Neuron)을 구분하는 데 도움이 된다.

활성화 희소성(Activation Sparsity)은 활성화값이 0이거나 충분히 0에 가까운 값의 비율을 나타낸다. 적절한 수준의 희소성(Moderate Sparsity)은 효율적이고 선택적인 표현(Efficient and Selective Representation)을 형성하는 데 기여할 수 있으며, 특히 정류 활성화 함수(Rectified Activation Function)를 사용하는 신경망에서 이러한 특성이 나타난다. 그러나 과도한 희소성(Excessive Sparsity)은 유효 표현 용량(Effective Representational Capacity)을 감소시킬 수 있으며, 예상보다 낮은 희소성은 의도된 활성화 동작(Activation Behavior)이 정확하게 구현되지 않았음을 나타낼 수 있다.

활성화 폭발(Activation Explosion)은 정보가 연속적인 계층을 통과하면서 중간값(Intermediate Value)이 점진적으로 증가할 때 발생한다. 이러한 동작은 과도한 가중치 규모(Weight Scale), 불안정한 변환(Unstable Transformation), 부적절한 정규화(Inappropriate Normalization)에서 비롯될 수 있다. 계층별 활성화 노름(Activation Norm)과 최대 절댓값(Maximum Absolute Value)을 모니터링하면 수치적 증폭(Numerical Amplification)이 시작되는 위치와 궁극적으로 오버플로(Overflow)가 발생할 수 있는 위치를 식별하는 데 도움이 된다.

활성화 감쇠(Activation Attenuation)는 중간 신호(Intermediate Signal)가 신경망 전체를 통과하면서 점진적으로 약해지는 반대의 상태를 나타낸다. 극도로 작은 활성화 크기(Activation Magnitude)는 이후 계층(Later Layer)이 입력 샘플(Input Sample) 사이의 의미 있는 차이를 구분하는 능력을 감소시킬 수 있다. 활성화 분산(Activation Variance)과 샘플 수준의 표현 차이(Sample-Level Representation Difference)를 비교하면 정보가 지나치게 억제되고 있는지 식별하는 데 도움이 된다.

활성화 텐서(Activation Tensor)의 수치적 유효성(Numerical Validity) 역시 체계적으로 조사해야 한다. NaN(Not a Number)과 Inf(Infinity)는 연속적인 계층을 통해 전파되어 최종 손실 계산(Final Loss Calculation)을 오염시킬 수 있다. 각 계산 단계(Computational Stage)에서 유한한 값(Finite Value)의 비율을 기록하면 개발자는 최종적인 실패만을 조사하는 대신 유효하지 않은 수치 결과(Invalid Numerical Result)를 최초로 생성한 계층을 식별할 수 있다.

활성화 통계는 사용자 정의 신경망 계층(Custom Neural Network Layer)의 순전파 메서드(Forward Method) 내부에서 직접 수집할 수 있다. 각 계층은 전용 속성(Dedicated Attribute)을 통해 가장 최근의 출력값을 노출하거나 중간 결과(Intermediate Result)를 반환하기 위한 선택적 메커니즘(Optional Mechanism)을 제공할 수 있다. 이러한 메커니즘은 순전파 계산(Forward Computation)의 수학적 동작(Mathematical Behavior)을 보존해야 하며 매개변수 갱신 연산(Parameter Update Operation)으로부터 독립적인 상태를 유지해야 한다.

더욱 확장 가능한 구현(Extensible Implementation)은 콜백(Callback) 또는 훅(Hook) 메커니즘을 통해 활성화 모니터링을 도입할 수 있다. 이러한 메커니즘은 개별 계층 구현(Layer Implementation)에 상당한 수정사항을 적용하지 않고도 외부 진단 구성요소(External Diagnostic Component)가 중간 계층 출력(Intermediate Layer Output)을 전달받을 수 있도록 한다. 시각화 책임(Visualization Responsibility)과 계산 책임(Computational Responsibility)을 분리하면 모듈성(Modularity)이 향상되고 서로 다른 신경망 아키텍처 전체에서 일관된 모니터링(Consistent Monitoring)을 지원할 수 있다.

NumPy 기반 구현(NumPy-Based Implementation)에서는 표준 배열 연산(Standard Array Operation)을 사용하여 활성화 통계를 계산할 수 있다. 평균(mean), 표준편차(std), 최솟값(min), 최댓값(max), 백분위수(percentile), 유한값 검사(isfinite)와 같은 함수는 수치 검사(Numerical Inspection)에 필요한 기본적인 측정값을 제공한다. 활성화 희소성은 사전에 정의된 영 또는 근사 영 조건(Zero or Near-Zero Condition)을 충족하는 텐서 원소(Tensor Element)의 비율을 계산함으로써 추정할 수 있다.

활성화 텐서는 차원 구조(Dimensional Structure)에 따라 분석되어야 한다. 완전 연결 신경망(Fully Connected Neural Network)에서 활성화 행렬(Activation Matrix)은 일반적으로 배치 차원(Batch Dimension)과 특징 차원(Feature Dimension)을 포함한다. 배치 차원을 따라 통계값을 계산하면 개별 뉴런의 동작(Individual Neuron Behavior)을 파악할 수 있으며, 특징 차원을 따라 통계값을 집계하면 각 입력 샘플에 대해 생성된 전반적인 표현(Overall Representation)에 관한 정보를 얻을 수 있다.

뉴런 수준의 활성화 분석(Neuron-Level Activation Analysis)은 서로 다른 입력 샘플에 일관되게, 선택적으로 또는 약하게 반응하는 유닛(Unit)을 식별할 수 있다. 다양한 관측값(Diverse Observation)에 대해 거의 일정한 출력을 생성하는 뉴런은 제한적인 판별 정보(Discriminative Information)만을 제공할 수 있다. 그러나 특정 상수 응답(Constant Response)이나 희소 응답(Sparse Response)은 전체 아키텍처에서 여전히 유용할 수 있으므로 이러한 동작은 해당 계층의 의도된 기능(Intended Function)과 관련하여 해석해야 한다.

히트맵(Heatmap)은 수치값(Numerical Value)을 색상 강도(Color Intensity)와 연결함으로써 활성화 행렬의 구조화된 표현(Structured Representation)을 제공한다. 완전 연결 계층(Fully Connected Layer)의 경우 하나의 차원은 입력 샘플을 나타내고 다른 차원은 뉴런을 나타낼 수 있다. 이러한 표현은 반복적으로 나타나는 활성화 패턴(Recurring Activation Pattern), 비활성 유닛(Inactive Unit), 비정상적으로 강한 응답(Unusually Strong Response), 서로 다른 관측값으로부터 생성된 표현 사이의 유사성(Representation Similarity)을 식별하는 데 도움이 된다.

활성화 히트맵(Activation Heatmap)과 히스토그램을 해석할 때 수치적 스케일(Numerical Scale)의 선택은 중요하다. 모든 계층에 대해 표시 범위(Display Range)를 자동으로 조정하면 활성화 크기의 상당한 차이가 은폐될 수 있다. 동등한 계층(Equivalent Layer)이나 학습 체크포인트(Training Checkpoint)를 비교할 때 일관된 스케일(Consistent Scale)을 사용하면 실제 변화를 파악하는 데 도움이 되며, 개별적으로 조정된 스케일은 세밀한 내부 패턴(Fine-Grained Internal Pattern)을 조사하는 데 유용할 수 있다.

활성화 모니터링은 모델 매개변수(Model Parameter)가 갱신됨에 따라 중간 표현이 변화하므로 학습 과정 전체에서 지속되어야 한다. 선택된 에포크(Selected Epoch)에서 활성화 통계를 기록하면 개발자는 초기에 안정적이었던 분포(Stable Distribution)가 계속 안정적인 상태를 유지하는지 조사할 수 있다. 활성화 크기, 희소성, 포화의 급격한 변화(Sudden Change)는 학습률 조정(Learning Rate Adjustment), 불안정한 최적화 알고리즘 갱신(Unstable Optimizer Update), 새롭게 발생하는 수치적 문제(Emerging Numerical Problem)와 관련될 수 있다.

정규화 계층(Normalization Layer) 전후의 활성화 분포를 비교하면 정규화의 정확성(Normalization Correctness)에 관한 유용한 정보를 얻을 수 있다. 배치 정규화(Batch Normalization)와 계층 정규화(Layer Normalization)는 중간 표현의 특정 통계적 특성(Statistical Property)을 제어하도록 설계되었다. 예상하지 못한 평균, 분산 또는 극단적인 값(Extreme Value)은 잘못된 정규화 축(Normalization Axis), 부정확한 분산 계산(Variance Calculation), 수치 안정화 상수(Numerical Stabilization Constant)의 부적절한 처리를 나타낼 수 있다.

활성화 측정값(Activation Measurement)을 해석할 때는 학습 모드(Training Mode)와 평가 모드(Evaluation Mode)를 고려해야 한다. 드롭아웃(Dropout)은 학습 과정에서 의도적으로 활성화 패턴을 변경하며, 배치 정규화는 평가 과정에서 서로 다른 통계적 정보(Statistical Information)를 사용할 수 있다. 일관되지 않은 실행 모드(Execution Mode)에서 얻어진 활성화값을 비교하면 신경망 안정성(Network Stability)이나 표현 품질(Representation Quality)에 대해 잘못된 결론을 도출할 수 있다.

대표 입력 선택(Representative Input Selection)은 활성화 시각화에서 또 다른 중요한 고려사항이다. 단일 입력 샘플(Single Input Sample)은 전체 데이터셋(Complete Dataset)에 걸친 활성화 동작을 드러내지 못할 수 있다. 다양한 클래스(Diverse Class), 특징 범위(Feature Range), 운영 조건(Operating Condition)을 포함하는 여러 배치를 모니터링하면 관찰된 활성화 패턴이 체계적인 현상(Systematic Behavior)인지 특정 관측값(Particular Observation)에 국한된 현상인지 더욱 신뢰할 수 있게 이해할 수 있다.

활성화 시각화는 과적합(Overfitting)과 과소적합(Underfitting)에 대한 조사도 지원할 수 있다. 학습 샘플과 검증 샘플(Validation Sample)로부터 생성된 내부 표현을 비교하면 활성화 분포 또는 응답 패턴(Response Pattern)의 차이를 발견할 수 있다. 그러나 활성화 측정값만으로는 일반화 성능(Generalization Performance)을 확립할 수 없으므로 항상 독립적인 평가 지표(Independent Evaluation Metric) 및 학습 곡선(Learning Curve)과 함께 해석해야 한다.

차원 축소 기법(Dimensionality Reduction Technique)은 고차원 활성화 표현(High-Dimensional Activation Representation)을 조사하는 데 도움이 될 수 있다. 주성분 분석(Principal Component Analysis, PCA), t-분포 확률적 이웃 임베딩(t-Distributed Stochastic Neighbor Embedding, t-SNE), 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)은 탐색적 분석(Exploratory Analysis)을 위해 중간 특징(Intermediate Feature)을 저차원 공간(Lower-Dimensional Space)으로 투영할 수 있다. 겉으로 나타나는 군집화(Clustering)나 분리(Separation)는 유용한 진단 정보를 제공할 수 있지만, 투영된 거리(Projected Distance)와 군집 구조(Cluster Structure)를 표현 품질에 대한 결정적인 증거로 자동 해석해서는 안 된다.

활성화 시각화는 분석을 위해 중간 텐서(Intermediate Tensor)를 보존할 때 계산 및 메모리 오버헤드(Computational and Memory Overhead)를 발생시킨다. 신경망 깊이(Network Depth)와 데이터셋 크기(Dataset Size)가 증가함에 따라 모든 배치에서 발생하는 모든 활성화값을 저장하는 것은 비현실적일 수 있다. 선택적 계층 모니터링(Selective Layer Monitoring), 주기적 샘플링(Periodic Sampling), 점진적 통계 집계(Incremental Statistical Aggregation)는 유용한 진단 정보를 보존하면서 더욱 효율적인 대안을 제공한다.

재현 가능한 활성화 분석(Reproducible Activation Analysis)을 위해서는 일관된 입력 배치(Input Batch), 난수 시드(Random Seed), 실행 모드, 모니터링 구성(Monitoring Configuration)이 필요하다. 개발자는 해당 학습 에포크(Training Epoch), 계층 식별자(Layer Identifier), 매개변수 체크포인트(Parameter Checkpoint), 관련 전처리 설정(Preprocessing Setting)을 기록해야 한다. 이러한 기록을 활용하면 의심스러운 활성화 패턴(Suspicious Activation Pattern)을 재구성하고 서로 다른 초기화 방법(Initialization Method), 아키텍처, 최적화 전략(Optimization Strategy)에 걸쳐 체계적으로 비교할 수 있다.

궁극적으로 활성화 시각화는 독립적인 분석 연산(Isolated Analytical Operation)으로 다루기보다는 신경망 프레임워크(Neural Network Framework)의 디버깅 인프라스트럭처(Debugging Infrastructure)에 통합되어야 한다. 활성화 분포, 수치적 유효성, 포화, 희소성, 표현 변화(Representation Change)에 대한 체계적인 검사(Systematic Inspection)는 순전파에 대한 직접적인 통찰(Direct Insight)을 제공한다. 이러한 기법을 기울기 시각화(Gradient Visualization) 및 성능 모니터링(Performance Monitoring)과 결합하면 처음부터 구현된 신경망을 진단하기 위한 신뢰할 수 있는 기반(Reliable Foundation)을 확립할 수 있다.

## 06.08 Gradient Visualization [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

기울기 시각화(Gradient Visualization)는 개발자가 역전파(Backward Propagation) 과정에서 학습 신호(Learning Signal)가 신경망을 통해 어떻게 전파되는지 조사할 수 있도록 하는 근본적인 디버깅 기법(Debugging Technique)이다. 손실 곡선(Loss Curve)은 최적화(Optimization)의 전반적인 진행 상황을 설명하지만 개별 매개변수(Parameter)가 의미 있는 기울기를 전달받는지는 직접적으로 보여주지 않는다. 기울기 분포(Gradient Distribution)를 조사하면 수치적 불안정성(Numerical Instability), 연결이 단절된 매개변수(Disconnected Parameter), 비효율적인 학습(Ineffective Learning)을 식별하는 데 도움이 된다.

신경망을 처음부터 구현(From Scratch Implementation)할 때 개발자는 기울기에 접근하고 이를 분석하기 위한 메커니즘(Mechanism)을 명시적으로 확립해야 한다. NumPy 기반의 최소 프레임워크(Minimal Framework)는 자동 기울기 모니터링 유틸리티(Automatic Gradient Monitoring Utility)를 제공하지 않을 수 있다. 따라서 기울기 수집(Gradient Collection)과 통계적 검사(Statistical Inspection)는 역전파 루틴(Backward Propagation Routine)에 통합되거나 정상적인 계산 동작(Computational Behavior)을 보존하는 독립적인 진단 구성요소(Independent Diagnostic Component)를 통해 구현되어야 한다.

기울기(Gradient)는 특정 매개변수 또는 중간 계산값(Intermediate Computational Value)의 변화에 대한 손실 함수(Loss Function)의 민감도(Sensitivity)를 나타낸다. 역전파 과정에서 기울기는 연속적인 연산(Operation)에 연쇄 법칙(Chain Rule)을 적용함으로써 계산된다. 기울기 시각화는 이러한 민감도를 관찰할 수 있도록 하여 개발자가 학습 신호가 초기 계층(Early Layer)에 도달하는지, 그리고 그 크기(Magnitude)가 합리적인 수치 범위(Numerical Range) 내에서 유지되는지 조사할 수 있도록 한다.

기울기 통계(Gradient Statistics)는 역전파를 조사하기 위한 실용적인 출발점을 제공한다. 유용한 측정값(Measurement)에는 기울기값의 평균(Mean), 표준편차(Standard Deviation), 최솟값(Minimum), 최댓값(Maximum), 중앙값(Median), 선택된 백분위수(Percentile)가 포함된다. 기울기 노름(Gradient Norm)과 최대 절댓값(Maximum Absolute Magnitude)은 학습 신호의 전반적인 강도(Overall Strength)에 관한 추가적인 정보를 제공하며, 유한값 검사(Finite-Value Check)는 수치적 실패(Numerical Failure)를 식별하는 데 도움이 된다.

히스토그램(Histogram)은 개별 기울기값을 사전에 정의된 수치 구간(Numerical Interval)으로 그룹화함으로써 기울기 분포를 요약한다. 0 주변에 집중된 분포는 약한 학습 신호(Weak Learning Signal)를 나타낼 수 있는 반면, 비정상적으로 넓은 분포(Unusually Broad Distribution)는 과도한 기울기 크기(Excessive Gradient Magnitude)를 나타낼 수 있다. 비대칭 분포(Asymmetric Distribution)와 극단적인 이상치(Extreme Outlier)는 아키텍처(Architecture) 및 손실 함수와 관련하여 추가적인 조사가 필요한 특성을 드러낼 수 있다.

계층별 기울기 시각화(Layer-Wise Gradient Visualization)는 서로 다른 신경망 구성요소(Network Component)에서 기울기 동작(Gradient Behavior)이 상당히 달라질 수 있기 때문에 특히 유용하다. 연속적인 계층의 기울기 노름을 기록하면 역전파 과정에서 신호가 점진적으로 약해지거나 강해지는지 파악할 수 있다. 이러한 패턴은 기울기 소실(Vanishing Gradient)이나 기울기 폭발(Exploding Gradient)을 나타낼 수 있으며, 특히 대표적인 배치(Representative Batch)와 학습 반복(Training Iteration) 전체에서 지속적으로 나타날 때 더욱 그러하다.

기울기 소실(Vanishing Gradient)은 학습 신호가 초기 계층을 향해 전파되는 과정에서 지나치게 작아질 때 발생한다. 포화된 활성화 함수(Saturated Activation Function)를 사용하거나 유효 미분값(Effective Derivative)이 작은 변환을 반복적으로 수행하는 신경망은 이러한 상태에 특히 취약하다. 신경망 깊이(Network Depth)에 따른 기울기를 모니터링하면 효과적인 표현 학습(Representation Learning)에 필요한 매개변수 갱신(Parameter Update)이 불충분해질 수 있는 계층을 식별하는 데 도움이 된다.

기울기 폭발(Exploding Gradient)은 역전파 과정에서 지나치게 큰 기울기 크기가 생성될 때 발생한다. 큰 가중치(Weight)나 미분값(Derivative)에 의한 반복적인 곱셈(Repeated Multiplication)은 학습 신호를 증폭시켜 궁극적으로 불안정한 매개변수 갱신(Unstable Parameter Update)이나 수치적 오버플로(Numerical Overflow)를 유발할 수 있다. 기울기 노름과 극단값(Extreme Value)을 추적하면 개발자는 증폭(Amplification)이 발생하는 계산 단계(Computational Stage)를 식별하고 적절한 교정 조치(Corrective Measure)를 평가할 수 있다.

기울기 시각화에서는 매개변수 기울기(Parameter Gradient)와 활성화 기울기(Activation Gradient)를 구분해야 한다. 매개변수 기울기는 학습 가능한 가중치(Trainable Weight)와 편향(Bias)이 어떻게 갱신되는지를 결정하는 반면, 활성화 기울기는 학습 신호가 중간 표현(Intermediate Representation)을 통해 어떻게 전파되는지를 설명한다. 두 가지 유형을 모두 조사하면 문제가 매개변수 계산(Parameter Computation)에서 발생하는지 또는 역전파 경로(Backward Propagation Pathway) 자체에서 발생하는지 더욱 완전하게 이해할 수 있다.

기울기 측정값(Gradient Measurement)은 처음에는 첫 번째 최적화 알고리즘 갱신(Optimizer Update) 이전에 수집해야 한다. 이를 통해 가중치 초기화(Weight Initialization), 활성화 함수(Activation Function), 신경망 아키텍처(Network Architecture), 입력 데이터(Input Data), 손실 함수 공식화(Loss Formulation)의 복합적인 영향을 반영하는 기준선(Baseline)을 확립할 수 있다. 이후의 측정값은 문제가 있는 기울기 동작이 초기화 단계부터 존재했는지 또는 최적화와 매개변수 변화(Parameter Change)의 결과로 발생했는지 보여줄 수 있다.

기울기 텐서(Gradient Tensor)의 수치적 유효성(Numerical Validity)은 역전파 과정 전체에서 조사되어야 한다. NaN(Not a Number)과 Inf(Infinity)는 유효하지 않은 미분값(Invalid Derivative), 0으로 나누기(Division by Zero), 불안정한 지수 연산(Unstable Exponential Operation), 손상된 중간 활성화값(Corrupted Intermediate Activation)에서 발생할 수 있다. 유한하지 않은 값(Nonfinite Value)을 최초로 생성하는 역전파 연산(Backward Operation)을 식별하는 것은 일반적으로 최적화 알고리즘 갱신 이후 유효하지 않은 매개변수를 탐지하는 것보다 더욱 유용한 정보를 제공한다.

0의 기울기(Zero-Valued Gradient)는 예상된 수학적 동작(Expected Mathematical Behavior)이나 구현 결함(Implementation Defect)을 모두 나타낼 수 있으므로 신중하게 해석해야 한다. 정류 선형 유닛(ReLU, Rectified Linear Unit) 활성화, 마스킹 연산(Masking Operation), 희소 연결(Sparse Connection)은 정상적으로 0의 기울기를 생성할 수 있다. 그러나 다양한 학습 샘플(Training Sample) 전체에서 지속적으로 의미 있는 기울기를 전달받지 못하는 매개변수는 연결이 단절된 계산 경로(Disconnected Computational Pathway)나 잘못된 미분 계산(Incorrect Derivative Calculation)을 나타낼 수 있다.

기울기 희소성(Gradient Sparsity)은 기울기 원소(Gradient Element) 중에서 0이거나 충분히 0에 가까운 값의 비율을 측정한다. 여러 계층과 학습 반복에 걸쳐 이러한 비율을 모니터링하면 최적화에 드물게 참여하는 매개변수를 식별하는 데 도움이 된다. 근사 영 기울기(Near-Zero Gradient)를 정의하는 데 사용되는 수치적 임계값(Numerical Threshold)은 문서화되어야 하며, 매개변수 규모(Parameter Scale), 수치 정밀도(Numerical Precision), 아키텍처 특성(Architectural Characteristic)과 관련하여 해석되어야 한다.

기울기 노름은 다차원 기울기 텐서(Multidimensional Gradient Tensor)의 크기를 간결하게 요약한다. L2 노름(L2 Norm)은 전반적인 기울기 강도(Overall Gradient Strength)를 측정하는 데 일반적으로 사용되며, 최대 절대 기울기(Maximum Absolute Gradient)는 극단적인 개별 기울기값을 강조한다. 더 큰 매개변수 텐서(Parameter Tensor)는 자연스럽게 더 큰 노름을 생성할 수 있으므로 제곱평균제곱근 기울기(Root Mean Square Gradient, RMS Gradient)는 서로 다른 크기의 계층 사이에서 더욱 비교 가능한 측정값을 제공할 수 있다.

기울기 크기(Gradient Magnitude)와 매개변수 크기(Parameter Magnitude) 사이의 관계는 추가적인 진단 정보를 제공한다. 대응하는 매개변수가 작으면 작은 기울기도 의미 있는 갱신(Meaningful Update)을 생성할 수 있는 반면, 더 큰 기울기라도 큰 매개변수에 대해서는 상대적으로 제한적인 영향을 미칠 수 있다. 기울기 대 매개변수 노름 비율(Gradient-to-Parameter Norm Ratio)은 이러한 관계의 특성을 파악하는 데 도움이 되지만, 실제 갱신(Actual Update)은 최적화 알고리즘의 동작(Optimizer Behavior)에도 의존한다.

갱신 대 매개변수 비율(Update-to-Parameter Ratio)은 최적화가 모델을 어떻게 변화시키는지에 대한 더욱 직접적인 지표(Direct Indicator)를 제공한다. 이러한 비율은 실제 매개변수 갱신의 크기와 기존 매개변수(Existing Parameter)의 크기를 비교한다. 지나치게 큰 비율은 불안정한 최적화(Unstable Optimization)를 나타낼 수 있으며, 지속적으로 무시할 수 있을 정도로 작은 비율은 작은 학습률(Learning Rate), 약한 기울기(Weak Gradient), 최적화 알고리즘 구성 문제(Optimizer Configuration Issue)로 인해 발생하는 비효율적인 학습을 드러낼 수 있다.

기울기 클리핑(Gradient Clipping)이 활성화된 경우 기울기 모니터링(Gradient Monitoring)은 클리핑 전후에 수행되어야 한다. 클리핑된 기울기(Clipped Gradient)만을 조사하면 원래의 기울기 폭발이 얼마나 심각했는지 은폐될 수 있다. 두 측정값을 비교하면 클리핑이 학습 신호를 얼마나 자주 수정하는지 판단하고, 클리핑이 간헐적인 보호 장치(Occasional Safeguard)로 동작하는지 또는 더욱 근본적인 수치적 불안정성을 지속적으로 보상하고 있는지 확인하는 데 도움이 된다.

기울기 누적(Gradient Accumulation)은 여러 역전파 과정(Backward Pass)에서 생성된 기울기가 최적화 알고리즘 갱신 이전에 결합될 수 있으므로 추가적인 고려사항을 도입한다. 잘못된 기울기 초기화(Gradient Clearing)는 학습 반복 전체에서 의도하지 않은 누적(Unintended Accumulation)을 유발할 수 있다. 반대로 기울기를 지나치게 자주 초기화하면 의도된 기여분(Intended Contribution)이 제거될 수 있다. 적절한 누적 경계(Accumulation Boundary)에서 기울기값을 모니터링하면 구현된 동작이 학습 구성(Training Configuration)과 일치하는지 검증하는 데 도움이 된다.

기울기의 규모(Gradient Scale)는 손실 함수에서 사용되는 축소 방식(Reduction Method)의 영향도 받는다. 배치 전체의 손실값을 합산(Summation)하는 방식은 일반적으로 평균화(Averaging)하는 방식과 서로 다른 기울기 크기를 생성한다. 일관되지 않은 축소 규약(Reduction Convention)은 기울기 통계가 배치 크기(Batch Size)에 의존하도록 만들고 최적화 동작에 의도하지 않은 변화를 유입시킬 수 있다. 따라서 기울기를 비교할 때는 손실 정규화(Loss Normalization)와 기울기 누적 설정(Accumulation Setting)을 고려해야 한다.

NumPy 기반 신경망 프레임워크(NumPy-Based Neural Network Framework)에서는 역전파 이후 표준 배열 연산(Standard Array Operation)을 사용하여 기울기 통계를 계산할 수 있다. 평균, 표준편차, 노름, 백분위수, 유한값 마스크(Finite-Value Mask)를 계산하는 함수는 필요한 수치 검사 기능(Numerical Inspection Capability)을 제공한다. 진단 루틴(Diagnostic Routine)은 기울기 텐서의 내용을 수정하거나 이후의 최적화 알고리즘 계산(Optimizer Computation)을 방해하지 않으면서 기울기 텐서를 읽어야 한다.

모듈형 기울기 모니터링 구성요소(Modular Gradient Monitoring Component)는 일관된 계층 식별자(Layer Identifier)와 매개변수 이름(Parameter Name)을 사용하여 학습 가능한 매개변수(Trainable Parameter)로부터 통계값을 수집할 수 있다. 이러한 설계는 개발자가 서로 다른 아키텍처에 걸쳐 가중치, 편향, 기타 학습 가능한 변수(Trainable Variable)를 비교할 수 있도록 한다. 진단 책임(Diagnostic Responsibility)을 역전파 계산(Backward Computation)으로부터 분리하면 불필요한 의존성(Dependency)이 감소하고 모니터링 인프라스트럭처(Monitoring Infrastructure)를 더욱 쉽게 확장하고 유지보수할 수 있다.

기울기 히트맵(Gradient Heatmap)은 매개변수 행렬(Parameter Matrix) 내부의 기울기값에 대한 공간적 또는 구조적 분포(Spatial or Structural Distribution)를 표현할 수 있다. 완전 연결 계층(Fully Connected Layer)에서 이러한 표현은 지속적으로 약한 학습 신호를 전달받는 행(Row)이나 열(Column)을 드러낼 수 있다. 학습 체크포인트(Training Checkpoint) 전체에서 동등한 행렬(Equivalent Matrix)을 비교하면 지속적인 비활성 상태(Persistent Inactivity), 집중된 기울기 패턴(Concentrated Gradient Pattern), 매개변수 그룹(Parameter Group) 사이의 예상하지 못한 차이를 식별하는 데 도움이 된다.

시간적 기울기 분석(Temporal Gradient Analysis)은 학습 과정 전체에서 기울기 통계가 어떻게 변화하는지 조사한다. 선택된 반복(Selected Iteration)이나 에포크(Epoch)에서 측정값을 기록하면 일시적인 변동(Temporary Fluctuation)과 지속적인 수치적 문제(Persistent Numerical Problem)를 구분하는 데 도움이 된다. 급격한 변화(Sudden Change)는 학습률 조정(Learning Rate Adjustment), 비정상적인 입력 배치(Unusual Input Batch), 최적화 알고리즘 상태 전이(Optimizer State Transition), 신경망이 학습하면서 발생하는 활성화 분포(Activation Distribution)의 변화와 관련될 수 있다.

로그 스케일(Logarithmic Scale)은 여러 계층 사이의 기울기 크기가 몇 자릿수 규모(Orders of Magnitude)에 걸쳐 차이를 보일 때 특히 유용하다. 양의 기울기 노름(Positive Gradient Norm)을 로그 표현(Logarithmic Representation)으로 나타내면 약한 학습 신호와 강한 학습 신호를 더욱 쉽게 비교할 수 있다. 그러나 시각화 과정(Visualization Process)이 중요한 진단 정보(Diagnostic Information)를 은폐하지 않도록 0의 기울기와 유한하지 않은 값은 명시적으로 처리(Explicit Handling)해야 한다.

기울기 검사(Gradient Checking)는 해석적으로 계산된 기울기(Analytically Calculated Gradient)와 유한 차분(Finite Difference)을 통해 얻어진 수치적 근삿값(Numerical Approximation)을 비교함으로써 기울기 시각화를 보완한다. 시각적으로 타당해 보이는 기울기 분포(Visually Plausible Gradient Distribution)가 수학적 정확성(Mathematical Correctness)을 보장하는 것은 아니다. 의심스러운 패턴(Suspicious Pattern)이 탐지되면 특정 대상을 중심으로 수행하는 기울기 검사(Targeted Gradient Checking)를 통해 문제가 잘못된 미분에서 발생하는지 또는 정상적인 신경망 동작(Legitimate Network Behavior)에서 비롯되는지 판단할 수 있다.

활성화 시각화(Activation Visualization)와 기울기 시각화는 순전파 계산(Forward Computation)과 역전파 계산이 밀접하게 관련되어 있으므로 함께 해석되어야 한다. 포화된 활성화값(Saturated Activation)은 약한 기울기의 원인을 설명할 수 있으며, 지나치게 큰 중간값(Intermediate Value)은 불안정한 역전파(Unstable Backward Propagation)에 기여할 수 있다. 두 측정값을 결합하면 초기화, 활성화 동작(Activation Behavior), 최적화 문제(Optimization Difficulty) 사이의 인과관계(Causal Relationship)를 파악하는 데 도움이 된다.

기울기 모니터링은 학습 과정 전체에서 완전한 텐서(Complete Tensor)를 보존할 경우 상당한 계산 및 메모리 오버헤드(Computational and Memory Overhead)를 발생시킬 수 있다. 선택적 매개변수 모니터링(Selective Parameter Monitoring), 주기적 샘플링(Periodic Sampling), 점진적 통계 집계(Incremental Statistical Aggregation)는 더욱 효율적인 대안을 제공한다. 이상 현상(Anomaly)이 탐지될 때만 상세한 기울기 텐서를 기록하면 자원 소비(Resource Consumption)를 불필요하게 증가시키지 않으면서 진단적 유용성(Diagnostic Usefulness)을 보존할 수 있다.

재현 가능한 기울기 분석(Reproducible Gradient Analysis)을 위해서는 일관된 입력 배치(Input Batch), 매개변수 체크포인트(Parameter Checkpoint), 난수 시드(Random Seed), 손실 함수 구성(Loss Configuration), 최적화 알고리즘 설정(Optimizer Setting)이 필요하다. 이러한 조건을 기록하면 개발자는 의심스러운 기울기 동작을 재구성하고 통제된 조건(Controlled Condition)에서 대안적인 구현(Alternative Implementation)을 비교할 수 있다. 궁극적으로 체계적인 기울기 시각화(Systematic Gradient Visualization)는 신뢰할 수 있는 신경망(Reliable Neural Network)을 처음부터 개발하기 위한 필수적인 디버깅 역량(Debugging Capability)을 확립한다.
