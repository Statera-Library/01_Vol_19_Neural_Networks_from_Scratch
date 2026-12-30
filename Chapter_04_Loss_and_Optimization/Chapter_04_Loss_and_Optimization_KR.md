**Volume 19. Neural Networks from Scratch**

# 04. Loss and Optimization

## 04.00 Loss Function Design

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

손실 함수(Loss Function)는 신경망(Neural Network)의 예측값과 목표 결과 사이의 차이를 측정 가능한 학습 목적(Learning Objective)으로 변환하는 수학적 메커니즘이다. 순전파(Forward Pass)가 신경망이 무엇을 예측하는지를 결정한다면, 손실 함수는 이러한 예측을 어떻게 평가해야 하는지를 결정한다. 손실 함수의 설계는 매개변수 최적화(Parameter Optimization) 과정에서 사용되는 기울기(Gradient)의 방향, 크기 및 안정성에 직접적인 영향을 미친다.

신경망을 처음부터 구현(From Scratch)할 때 손실 함수는 단순한 평가 공식이 아니라 독립적인 계산 구성 요소(Computational Component)로 취급해야 한다. 손실 함수는 출력 계층(Output Layer)과 역전파 메커니즘(Backpropagation Mechanism) 사이의 연결을 형성한다. 적절하게 정의된 손실 함수가 없다면 신경망은 아키텍처(Architecture)의 복잡성이나 표현 능력(Expressive Capacity)에 관계없이 내부 매개변수를 어떻게 변경해야 하는지 결정할 수 없다.

손실 함수와 평가 지표(Evaluation Metric)의 구분은 신경망 설계의 기본 원칙이다. 손실 함수는 기울기 기반 방법(Gradient-Based Method)을 통해 최적화할 수 있는 수학적 목적을 제공하는 반면, 평가 지표는 실제 요구사항에 따라 모델의 성능을 측정한다. 예를 들어, 분류 정확도(Classification Accuracy)는 예측 결과를 평가하는 데 유용하지만, 일반적으로 기울기 기반 최적화의 직접적인 목적으로는 적합하지 않다.

손실 함수는 일반적으로 두 가지 주요 입력을 받는다. 하나는 신경망에서 생성된 예측값(Prediction)이고, 다른 하나는 학습 데이터셋(Training Dataset)에서 제공되는 대응 목표값(Target Value)이다. 이러한 입력은 차원(Dimension), 수치적 표현(Numerical Representation) 및 의미적 특성(Semantic Meaning)이 서로 호환되어야 한다. 회귀 모델(Regression Model)은 연속적인 수치 값을 생성할 수 있으며, 분류 모델(Classification Model)은 가능한 범주를 나타내는 로짓(Logit) 또는 확률 분포(Probability Distribution)를 생성할 수 있다.

손실 함수의 수학적 특성(Mathematical Property)은 손실 함수가 학습을 얼마나 효과적으로 지원하는지를 결정한다. 역전파는 매개변수 기울기를 계산하기 위해 도함수(Derivative)를 필요로 하므로 미분 가능성(Differentiability)이 특히 중요하다. 일부 유용한 손실 함수에는 미분 불가능 지점(Non-Differentiable Point)이 존재하지만, 적절한 부분기울기 규칙(Subgradient Convention)을 통해 최적화를 지원할 수 있다. 연속성(Continuity), 수치적 안정성(Numerical Stability), 예측 가능한 기울기 동작 역시 중요한 설계 고려사항이다.

최소 신경망 프레임워크(Minimal Neural Network Framework)에서 손실 함수는 순방향 계산(Forward Computation)과 역방향 계산(Backward Computation)을 모두 지원하는 일관된 인터페이스(Interface)를 제공해야 한다. 순방향 메서드(Forward Method)는 예측값과 목표값으로부터 수치적 손실을 계산하고, 역방향 메서드(Backward Method)는 예측값에 대한 손실의 기울기를 계산한다. 이러한 분리를 통해 신경망 계층의 내부 구현을 변경하지 않고도 서로 다른 손실 함수를 교체할 수 있다.

손실 함수의 순방향 계산은 일반적으로 각각의 학습 샘플(Training Sample) 또는 출력 원소(Output Element)에 대한 개별 오차를 계산하는 것에서 시작한다. 이후 이러한 오차는 축소 연산(Reduction Operation)을 통해 하나의 스칼라 값(Scalar Value)으로 집계된다. 대표적인 축소 전략에는 합산(Summation)과 평균(Averaging)이 있다. 선택된 축소 방식은 보고되는 손실값의 해석을 결정하며, 역전파 과정에서 생성되는 기울기의 크기에도 영향을 미친다.

평균 축소(Mean Reduction)는 기울기의 크기가 배치 크기(Batch Size)에 의존하는 정도를 줄여주기 때문에 미니배치(Mini-Batch)를 사용하는 학습에서 특히 유용하다. 그러나 평균 계산 규칙(Averaging Convention)은 명시적으로 정의되어야 한다. 모든 출력 원소에 대해 평균을 계산하는 것과 학습 샘플에 대해서만 평균을 계산하는 것은 서로 다르다. 일관되지 않은 축소 전략은 예상하지 못한 기울기 스케일링(Gradient Scaling)을 발생시키고 학습률(Learning Rate) 선택을 불필요하게 어렵게 만들 수 있다.

역방향 메서드는 순방향 메서드에서 구현한 수학적 표현의 정확한 도함수를 재현해야 한다. 순방향 계산에서 누적 오차(Accumulated Error)를 전체 원소의 개수로 나누었다면, 역방향 계산에서도 동일한 정규화 계수(Normalization Factor)를 적용해야 한다. 수학적으로 올바른 도함수라 하더라도 해당 순방향 계산과 스케일링 방식이 일치하지 않으면 잘못된 학습 동작(Training Behavior)을 발생시킬 수 있다.

평균 제곱 오차(Mean Squared Error, MSE)는 회귀 문제(Regression Problem)를 위한 기본적인 손실 함수이다. 평균 제곱 오차는 예측값과 목표값 사이의 차이를 제곱한 후 평균을 계산하며, 큰 예측 오차에 상대적으로 더 큰 페널티(Penalty)를 부여한다. 도함수는 예측 오차에 비례하므로 부드러운 최적화 신호(Optimization Signal)를 제공한다. 그러나 극단적인 관측값에 민감하기 때문에 데이터셋에 상당한 이상치(Outlier)가 포함되어 있을 경우 강건성(Robustness)이 저하될 수 있다.

평균 절대 오차(Mean Absolute Error, MAE)는 예측값과 목표값 사이의 절대적인 차이의 평균을 측정하는 대안적인 회귀 목적 함수(Regression Objective)이다. 제곱 오차와 달리 페널티는 예측 오차의 크기에 비례하여 선형적으로 증가한다. 이러한 특성은 이상치에 대한 강건성을 향상시킨다. 그러나 오차가 0인 지점에서는 도함수가 정의되지 않으며, 해당 지점을 제외한 영역에서는 일반적으로 도함수의 크기가 일정하므로 명시적인 기울기 계산 규칙(Gradient Convention)이 필요하다.

제곱 오차(Squared Error)와 절대 오차(Absolute Error) 사이의 선택은 손실 함수 설계가 바람직한 모델 동작에 대한 가정(Assumption)을 어떻게 반영하는지를 보여준다. 제곱 오차는 신경망이 큰 편차를 적극적으로 감소시키도록 유도하는 반면, 절대 오차는 서로 다른 오차 크기에 대해 상대적으로 균일한 방식으로 페널티를 부여한다. 따라서 적절한 목적 함수(Objective Function)는 데이터셋의 통계적 특성(Statistical Characteristic)과 예측 오차가 실제 환경에서 초래하는 결과에 따라 결정된다.

분류 문제(Classification Problem)에서는 출력의 확률적 또는 범주적 특성을 반영하는 손실 함수가 필요하다. 교차 엔트로피(Cross-Entropy)는 목표 확률 분포(Target Probability Distribution)와 신경망이 예측한 확률 분포 사이의 불일치 정도를 측정한다. 정답 클래스(Correct Class)에 낮은 확률을 할당하는 경우 페널티를 부여함으로써 교차 엔트로피는 모델이 관측된 레이블(Label)과 일치하는 예측을 생성하도록 유도하며, 효과적인 기울기 기반 학습(Gradient-Based Learning)을 지원한다.

출력 활성화 함수(Output Activation Function)와 손실 함수 사이의 관계는 신중하게 설정되어야 한다. 이진 분류(Binary Classification)는 일반적으로 시그모이드(Sigmoid) 기반 확률 모델링과 이진 교차 엔트로피(Binary Cross-Entropy)를 결합한다. 상호 배타적인 다중 클래스 분류(Multiclass Classification)는 일반적으로 소프트맥스(Softmax)와 범주형 교차 엔트로피(Categorical Cross-Entropy)를 사용한다. 회귀 작업(Regression Task)은 제한되지 않은 연속적인 값을 표현해야 하는 경우가 많으므로 선형 출력(Linear Output)을 자주 사용한다.

특히 중요한 구현 원칙은 로짓(Logit)과 확률(Probability)을 명확하게 구분하는 것이다. 로짓은 출력 계층에서 생성되는 정규화되지 않은 수치적 점수(Numerical Score)이며, 확률은 활성화 함수(Activation Function)를 통해 변환된 정규화된 값이다. 손실 함수는 어떤 표현 방식을 입력으로 요구하는지 명확하게 정의해야 한다. 확률 변환(Probability Transformation)을 두 번 적용하거나 원시 로짓(Raw Logit)을 확률로 취급하면 손실 계산과 기울기 계산이 모두 잘못될 수 있다.

소프트맥스와 교차 엔트로피를 하나의 통합 계산 연산(Unified Computational Operation)으로 결합하면 상당한 수치적 및 계산적 이점을 얻을 수 있다. 소프트맥스 확률을 직접 계산한 후 로그(Logarithm)를 적용하는 방식은 오버플로(Overflow), 언더플로(Underflow) 또는 정의되지 않은 값(Undefined Value)을 발생시킬 수 있다. 로그 합 지수 변환(Log-Sum-Exp Transformation)을 기반으로 하는 안정적인 구현은 불필요한 극단적 수치값을 방지하며, 원래 로짓에 대한 기울기 계산을 단순화한다.

수치적 안정성은 선택적인 개선사항이 아니라 필수적인 요구사항으로 고려되어야 한다. 로그, 지수 함수(Exponential Function), 나눗셈 및 큰 수치값을 포함하는 연산은 유한 정밀도 산술(Finite-Precision Arithmetic) 환경에서 무한대(Infinity) 또는 정의되지 않은 결과를 생성할 수 있다. 안정적인 수학적 변환(Mathematical Transformation), 적절한 데이터 유형(Data Type), 수치 입력에 대한 명시적인 검증(Validation)은 잘못된 값이 신경망 전체로 전파되는 것을 방지하는 데 도움이 된다.

목표값의 표현 방식 역시 손실 함수 구현에 영향을 미친다. 다중 클래스 분류의 목표값은 정수형 클래스 인덱스(Integer Class Index) 또는 원-핫 인코딩 벡터(One-Hot Encoded Vector)로 표현될 수 있다. 두 가지 표현 방식은 동일한 범주형 목적(Categorical Objective)을 나타낼 수 있지만, 서로 다른 계산 절차(Computational Procedure)를 필요로 한다. 잘 설계된 프레임워크는 지원하는 목표값 형식을 정의하고, 계산을 수행하기 전에 호환되지 않는 차원이나 유효하지 않은 클래스 인덱스를 거부해야 한다.

손실 함수는 샘플 중요도(Sample Importance) 또는 클래스 빈도(Class Frequency)의 차이를 처리하기 위한 추가적인 가중치 부여 메커니즘(Weighting Mechanism)을 포함할 수 있다. 불균형 분류 데이터셋(Imbalanced Classification Dataset)에서는 희소 범주(Rare Category)와 관련된 오차가 전체 목적 함수에 상대적으로 적게 기여할 수 있다. 적절한 가중치를 할당하면 최적화 과정에서 이러한 범주의 영향력을 증가시킬 수 있지만, 과도한 가중치는 불안정한 기울기 또는 바람직하지 않은 예측 편향(Prediction Bias)을 유발할 수 있다.

더 복잡한 학습 목적은 여러 개별 손실 항(Loss Term)을 하나의 스칼라 목적 함수(Scalar Objective Function)로 결합할 수 있다. 예를 들어, 분류와 회귀를 동시에 수행하는 신경망은 교차 엔트로피와 제곱 오차의 가중 결합(Weighted Combination)을 최적화할 수 있다. 각 손실 항의 상대적 계수(Relative Coefficient)는 개별 작업이 매개변수 갱신(Parameter Update)에 얼마나 강하게 영향을 미치는지를 결정한다. 따라서 손실 크기의 균형을 조정하는 것은 다중 작업 학습(Multi-Task Learning)의 중요한 요소이다.

정규화 항(Regularization Term)은 바람직하지 않은 매개변수 구성을 억제하기 위해 전체 최적화 목적(Optimization Objective)에 포함될 수 있다. 예를 들어, L2 페널티(L2 Penalty)는 선택된 모델 매개변수의 제곱 크기에 비례하는 비용을 추가한다. 이러한 페널티를 처음부터 구현할 때는 해당 도함수가 매개변수 기울기에 일관되게 포함되어야 한다. 또한 목적 함수 기반 정규화(Objective-Based Regularization)와 분리형 가중치 감쇠(Decoupled Weight Decay)를 명확하게 구분해야 한다.

손실 함수와 최적화 알고리즘(Optimizer)은 아키텍처 관점에서 독립적으로 유지되어야 한다. 손실 함수는 신경망이 무엇을 최소화해야 하는지를 정의하는 반면, 최적화 알고리즘은 계산된 기울기를 사용하여 매개변수를 어떻게 갱신해야 하는지를 결정한다. 이러한 분리를 통해 동일한 목적 함수를 확률적 경사 하강법(Stochastic Gradient Descent, SGD), 모멘텀(Momentum), 네스테로프 가속(Nesterov Acceleration), RMSProp 또는 Adam과 함께 수학적 구현의 변경 없이 사용할 수 있다.

학습률 선택(Learning Rate Selection)은 손실 함수와 기울기의 수치적 규모(Numerical Scale)에 밀접하게 관련되어 있다. 손실 함수에 상수를 곱하면 기울기에도 동일한 상수가 곱해지며, 이는 일반적인 경사 하강법(Gradient Descent)에서 실질적인 갱신 크기(Effective Update Magnitude)를 변화시킨다. 따라서 손실 축소 방식이나 가중치 계수(Weighting Coefficient)를 변경할 경우 학습률과 기타 최적화 하이퍼파라미터(Optimization Hyperparameter)를 재검토해야 할 수 있다.

사용자 정의 손실 함수(Custom Loss Function)는 원하는 학습 동작을 수학적으로 정의하는 것에서 시작하여 개발해야 한다. 순방향 표현(Forward Expression)은 의도한 페널티를 나타내야 하며, 역방향 표현(Backward Expression)은 유효한 도함수 또는 부분기울기를 제공해야 한다. 구현은 이러한 관계를 충분히 이해한 이후에 진행해야 한다. 이러한 접근 방식은 그럴듯한 손실값을 생성하지만 잘못된 최적화 신호를 제공하는 목적 함수를 구성할 위험을 감소시킨다.

기울기 검사(Gradient Checking)는 손실 함수 구현을 검증하기 위한 체계적인 방법을 제공한다. 역방향 메서드에서 얻은 해석적 기울기(Analytical Gradient)는 예측값에 작은 섭동(Perturbation)을 적용하여 계산한 수치적 근사값(Numerical Approximation)과 비교할 수 있다. 적절한 수치적 허용 오차(Numerical Tolerance) 범위 내에서 두 결과가 일치한다면 순방향 계산과 역방향 계산이 일관된다는 근거를 확보할 수 있다. 다만 미분 불가능 지점에서는 특별한 주의가 필요하다.

손실 함수 테스트(Loss Function Testing)는 일반적인 입력, 경계 조건(Boundary Condition), 극단적인 수치값 및 다양한 배치 크기를 포함해야 한다. 완벽한 예측은 예상되는 최소 손실값을 생성해야 하며, 일반적인 지도학습 목적 함수(Supervised Learning Objective)에서는 예측이 점차 부정확해질수록 더 큰 페널티가 발생해야 한다. 또한 테스트는 기울기의 차원, 축소 방식의 일관성(Reduction Consistency), 목표값 검증(Target Validation), 수치적 오버플로 및 언더플로에 대한 저항성을 확인해야 한다.

전체 학습 파이프라인(Training Pipeline)에서 손실 함수는 예측과 최적화 사이의 전환 지점(Transition Point) 역할을 수행한다. 신경망은 먼저 순전파(Forward Propagation)를 통해 예측값을 생성하고, 손실 구성 요소(Loss Component)는 이러한 예측값을 평가한다. 이후 역전파는 계산 구조(Computational Structure)를 따라 결과 기울기를 전달한다. 최적화 알고리즘은 지정된 갱신 규칙(Update Rule)에 따라 학습 가능한 매개변수(Trainable Parameter)를 갱신한다.

궁극적으로 효과적인 손실 함수 설계(Loss Function Design)는 수학적 목적, 계산 인터페이스(Computational Interface), 수치적 동작(Numerical Behavior) 및 실제 학습 요구사항 사이의 일관성을 필요로 한다. 처음부터 구현하는 신경망 프레임워크(From-Scratch Neural Network Framework)는 모듈화되고, 미분 가능하며, 수치적으로 안정적이고, 독립적으로 테스트할 수 있는 손실 구성 요소를 제공해야 한다. 이러한 원칙은 표준 회귀 및 분류 손실 함수의 구현, 사용자 정의 목적 함수의 개발, 그리고 더욱 정교한 최적화 알고리즘(Optimization Algorithm)의 통합을 위한 기반을 형성한다.

## 04.01 MSE and MAE [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

평균 제곱 오차(Mean Squared Error, MSE)와 평균 절대 오차(Mean Absolute Error, MAE)는 회귀 문제(Regression Problem)와 신경망 최적화(Neural Network Optimization)에서 사용되는 두 가지 기본적인 손실 함수(Loss Function)이다. 두 함수 모두 예측값과 대응하는 목표값 사이의 불일치 정도를 측정하지만, 예측 오차(Prediction Error)에 서로 다른 수학적 페널티(Mathematical Penalty)를 적용한다. 이러한 특성의 차이는 기울기 동작(Gradient Behavior), 수렴(Convergence), 강건성(Robustness) 및 학습된 모델의 통계적 특성(Statistical Property)에 영향을 미친다.

신경망을 처음부터 구현(From Scratch)할 때 MSE와 MAE는 손실 계산(Loss Computation)과 역전파(Backpropagation) 사이의 관계를 이해하기 위한 실용적인 출발점을 제공한다. 더욱 복잡한 분류 목적 함수(Classification Objective)와 달리 이러한 함수는 예측값과 목표값 사이의 수치적 차이에 직접적으로 작용한다. 상대적으로 단순한 수학적 구조(Mathematical Structure)는 최소 신경망 프레임워크(Minimal Neural Network Framework)를 개발하고 검증하는 데 특히 적합하다.

평균 제곱 오차는 예측값과 목표값 사이의 차이를 제곱한 후 평균을 계산한다. 각각의 예측 오차를 자기 자신과 곱한 다음, 계산된 값들을 집계하고 전체 원소의 개수로 나눈다. 제곱 연산(Squaring Operation)은 양의 오차와 음의 오차가 목적 함수(Objective Function)에 동일한 방식으로 기여하도록 보장하는 동시에, 목표값으로부터 크게 벗어난 예측에 상대적으로 훨씬 큰 페널티를 부여한다.

MSE의 수학적 공식(Mathematical Formulation)은 L = (1/N) × Σ(ŷᵢ − yᵢ)²로 표현할 수 있다. 여기서 N은 평가 대상 원소의 전체 개수를 나타내고, ŷᵢ는 개별 예측값(Individual Prediction)을 나타내며, yᵢ는 이에 대응하는 목표값(Target Value)을 나타낸다. 계산된 손실은 음이 아닌 스칼라(Nonnegative Scalar)이며, 모든 예측값이 목표값과 정확하게 일치할 때 0이 된다. 예측값의 불일치 정도가 커질수록 전체 목적 함수에 대한 기여도는 더욱 크게 증가한다.

평균 절대 오차는 예측값과 목표값 사이의 절대적인 차이의 평균을 계산한다. MAE는 각각의 예측 오차를 제곱하는 대신 절댓값 연산(Absolute Value Operation)을 통해 오차의 부호를 제거한다. 이러한 방식은 오차의 크기에 비례하여 선형적으로 증가하는 페널티를 생성한다. 결과적으로 MAE는 MSE보다 극단적인 예측 오차에 상대적으로 낮은 중요도를 부여하며, 학습 데이터셋(Training Dataset)에 이상치(Outlier)가 포함되어 있을 때 일반적으로 더 높은 강건성을 제공한다.

MAE의 수학적 공식은 L = (1/N) × Σ\|ŷᵢ − yᵢ\|로 표현할 수 있다. 여기서 절댓값 연산은 집계(Aggregation) 과정에서 서로 다른 부호를 가진 오차들이 상쇄되지 않도록 보장한다. MSE와 마찬가지로 MAE는 음이 아닌 스칼라 값을 생성하며, 모든 예측값이 목표값과 일치할 때 최솟값(Minimum Value)인 0에 도달한다. 그러나 MAE는 목표 변수(Target Variable)의 원래 측정 단위(Measurement Unit)를 유지하므로 수치적 해석(Numerical Interpretation)이 상대적으로 직관적이다.

이차 페널티(Quadratic Penalty)와 선형 페널티(Linear Penalty)의 차이는 개별 예측 오차를 살펴볼 때 명확하게 드러난다. 크기가 2인 오차는 제곱 오차(Squared Error)에 4만큼 기여하지만, 절대 오차(Absolute Error)에는 2만큼만 기여한다. 크기가 10인 오차는 제곱 오차에 100만큼 기여하지만, 절대 오차에는 10만큼만 기여한다. 이러한 차이는 각각의 손실 함수가 비정상적으로 부정확한 예측에 얼마나 강하게 반응하는지를 결정한다.

MSE의 역방향 계산(Backward Computation)은 예측값에 대해 수학적 표현을 미분함으로써 얻을 수 있다. 각각의 예측값에 대한 도함수(Derivative)는 2(ŷᵢ − yᵢ)/N으로 주어진다. 이러한 기울기(Gradient)는 예측 오차에 비례하므로 더 큰 오차는 더 강한 보정 신호(Corrective Signal)를 생성한다. 예측값이 목표값에 가까워질수록 기울기의 크기(Gradient Magnitude)는 점진적으로 감소하며, 이를 통해 더욱 정밀한 매개변수 조정(Parameter Adjustment)이 가능해진다.

MAE의 역방향 계산은 서로 다른 수학적 규칙(Mathematical Rule)을 따른다. 개별 예측값에 대한 도함수는 예측 오차가 0이 아닐 때 sign(ŷᵢ − yᵢ)/N으로 표현된다. 양의 오차는 양의 기울기를 생성하고, 음의 오차는 음의 기울기를 생성한다. MSE와 달리 가중치가 적용되지 않은 평균 축소(Unweighted Mean Reduction)에서는 예측값이 목표값으로부터 얼마나 멀리 떨어져 있는지에 관계없이 0이 아닌 모든 오차에 대한 기울기의 크기가 일정하게 유지된다.

절댓값 연산은 좌측 도함수(Left-Hand Derivative)와 우측 도함수(Right-Hand Derivative)가 서로 다르기 때문에 0인 지점에서 미분 가능하지 않다. 실제 신경망 구현에서는 이러한 문제를 부분기울기 규칙(Subgradient Convention)을 통해 처리한다. 예측값이 목표값과 정확하게 일치할 때 기울기 값을 0으로 선택하는 것이 일반적인 접근 방식이다. 이러한 규칙은 완벽하게 예측된 원소에 불필요한 보정 갱신(Corrective Update)을 발생시키지 않으면서 일관된 역방향 계산을 제공한다.

NumPy 기반 신경망 프레임워크(NumPy-Based Neural Network Framework)에서 MSE와 MAE를 개발할 때 두 손실 함수는 공통 인터페이스(Common Interface)를 따라야 한다. 순방향 메서드(Forward Method)는 예측값과 목표값을 입력받아 원소별 차이(Element-Wise Difference)를 계산하고 집계된 손실값을 반환한다. 역방향 메서드(Backward Method)는 예측값에 대한 해당 손실의 기울기를 반환한다. 일관된 인터페이스를 사용하면 신경망 계층(Network Layer)을 수정하지 않고도 학습 파이프라인(Training Pipeline)에서 손실 함수를 교체할 수 있다.

순방향 메서드는 이후 역전파 과정에서 사용하기 위해 예측 잔차(Prediction Residual)를 저장할 수 있다. MSE에서는 순방향 계산(Forward Computation) 과정에서 이러한 잔차를 제곱하고 평균을 계산하며, 역방향 메서드는 잔차에 적절한 정규화 계수(Normalization Factor)를 곱한다. MAE에서는 순방향 계산 과정에서 잔차를 절댓값으로 변환하고, 역방향 계산 과정에서는 잔차의 부호(Sign)를 사용한다. 잔차 캐싱(Residual Caching)은 이러한 연산 사이에서 발생하는 중복 계산(Redundant Computation)을 방지한다.

두 손실 함수 중 어느 것을 구현하더라도 축소 전략(Reduction Strategy)은 명시적으로 정의되어야 한다. 합계 축소(Sum Reduction)는 정규화 없이 모든 개별 오차를 집계하는 반면, 평균 축소(Mean Reduction)는 누적 오차를 평가 대상 원소의 개수로 나눈다. 축소되지 않은 출력(Unreduced Output)은 추가적인 처리를 위해 개별 손실값을 유지한다. 각각의 축소 전략은 손실의 수학적 해석을 변화시키며, 이에 대응하는 기울기 스케일링(Gradient Scaling) 요구사항을 결정한다.

다차원 예측(Multidimensional Prediction)에서는 배치 수준 평균(Batch-Level Averaging)과 원소 수준 평균(Element-Level Averaging)의 구분이 특히 중요하다. 샘플마다 여러 출력값을 생성하는 회귀 모델(Regression Model)은 모든 출력 원소에 대한 평균을 계산하거나, 각 샘플의 출력 오차를 합산한 후 전체 샘플에 대한 평균을 계산할 수 있다. 이러한 접근 방식은 동일한 예측값과 목표값을 사용하더라도 서로 다른 기울기 크기를 생성하므로 일관된 구현 규칙(Implementation Convention)이 필요하다.

형상 검증(Shape Validation)은 회귀 손실 함수를 처음부터 구현할 때 필요한 또 다른 필수 요구사항이다. 별도의 브로드캐스팅 동작(Broadcasting Behavior)이 명시적으로 설계되지 않았다면 예측값과 목표값은 일반적으로 동일한 차원(Dimension)을 가져야 한다. NumPy 브로드캐스팅(NumPy Broadcasting)은 호환되지 않는 표현을 더 큰 배열(Array)로 암묵적으로 확장하여 수학적으로 의도하지 않은 손실값을 생성할 수 있다. 명시적인 형상 검사(Shape Check)는 이러한 오류를 방지하고 학습 프레임워크의 신뢰성(Reliability)을 향상시키는 데 도움이 된다.

MSE와 MAE의 수치적 안정성(Numerical Stability)은 일반적으로 로그(Logarithm) 또는 지수 연산(Exponential Operation)을 포함하는 손실 함수보다 관리하기 쉽다. 그럼에도 불구하고 매우 큰 예측 잔차는 제곱 연산을 수행할 때 오버플로(Overflow)를 발생시킬 수 있으며, 특히 저정밀도 수치 표현(Low-Precision Numerical Representation)을 사용하는 경우 이러한 문제가 두드러진다. MAE는 제곱으로 인한 추가적인 증폭을 방지하지만, 뺄셈(Subtraction), 집계 및 절댓값 연산에서도 적절한 수치적 정밀도(Numerical Precision)가 필요하다.

이러한 손실 함수의 통계적 해석(Statistical Interpretation)은 적절한 손실 함수를 선택하기 위한 추가적인 지침을 제공한다. 기대 제곱 오차(Expected Squared Error)를 최소화하는 것은 목표 분포(Target Distribution)의 조건부 평균(Conditional Mean)을 추정하는 것에 해당하며, 기대 절대 오차(Expected Absolute Error)를 최소화하는 것은 조건부 중앙값(Conditional Median)을 추정하는 것에 해당한다. 적절한 가정하에서 MSE는 가우시안 관측 잡음(Gaussian Observation Noise)과 관련되며, MAE는 최대 가능도 추정(Maximum Likelihood Estimation)을 통해 라플라스 분포 관측 잡음(Laplace-Distributed Observation Noise)과 관련된다.

이러한 통계적 특성은 동일한 신경망 아키텍처(Neural Network Architecture)와 학습 데이터셋을 사용하더라도 MSE와 MAE가 서로 다른 예측을 생성할 수 있는 이유를 설명한다. 목표 분포가 비대칭적(Asymmetric)이거나 극단적인 관측값(Extreme Observation)을 포함하는 경우 조건부 평균과 조건부 중앙값은 상당한 차이를 보일 수 있다. 따라서 선택된 손실 함수는 최적화 동작(Optimization Behavior)뿐만 아니라 신경망이 학습하는 통계적 관계(Statistical Relationship)의 유형에도 영향을 미친다.

MSE는 큰 예측 오차가 바람직하지 않으며 이러한 오차에 더 강한 페널티를 부여해야 하는 경우에 특히 유용하다. 정밀 측정(Precision Measurement), 연속적인 센서 추정(Continuous Sensor Estimation) 또는 수치 예측(Numerical Forecasting)과 관련된 응용 분야는 이러한 특성으로부터 이점을 얻을 수 있다. 그러나 큰 잔차가 의미 있는 관측값이 아니라 손상된 측정값(Corrupted Measurement)이나 신뢰할 수 없는 주석(Unreliable Annotation)으로 인해 발생한다면, MSE는 모델이 해당 샘플에 과도한 학습 용량(Learning Capacity)을 할당하도록 만들 수 있다.

MAE는 데이터셋에 상당한 측정 잡음(Measurement Noise), 간헐적으로 발생하는 극단적인 관측값 또는 비대칭적인 목표 분포가 포함되어 있을 때 적합한 경우가 많다. 선형 페널티는 비정상적으로 큰 오차의 영향력을 감소시키고 더욱 강건한 추정(Robust Estimation)을 지원할 수 있다. 그러나 출력에 대한 기울기의 크기가 일정하다는 특성은 최적점(Optimum) 부근에서 세밀한 최적화(Fine-Grained Optimization)를 어렵게 만들 수 있으며, 특히 전체 학습 과정에서 고정 학습률(Fixed Learning Rate)을 사용하는 경우 이러한 문제가 나타날 수 있다.

이러한 손실 함수와 최적화 알고리즘(Optimization Algorithm) 사이의 상호작용도 고려해야 한다. MSE는 잔차가 감소함에 따라 자연스럽게 더 작은 출력 기울기(Output Gradient)를 생성하는 반면, MAE는 0이 아닌 잔차에 대해 일정한 출력 기울기 크기를 유지한다. 신경망 매개변수에 대한 기울기는 아키텍처와 중간 도함수(Intermediate Derivative)에도 의존하지만, 이러한 차이는 수렴 속도(Convergence Speed), 갱신 안정성(Update Stability) 및 학습률 선택(Learning Rate Selection)에 대한 민감도(Sensitivity)에 영향을 미칠 수 있다.

기울기 검사(Gradient Checking)는 두 손실 함수 구현의 정확성(Correctness)을 검증하기 위한 실용적인 방법을 제공한다. 개별 예측값에 작은 양의 섭동(Positive Perturbation)과 음의 섭동(Negative Perturbation)을 적용하고 이에 따른 손실값의 변화를 측정함으로써 수치적 도함수(Numerical Derivative)를 근사할 수 있다. 이러한 수치적 추정값은 역방향 메서드에서 생성되는 해석적 기울기(Analytical Gradient)와 일치해야 한다. MAE의 경우 잔차가 0이 되는 지점 주변에서 기울기 검사를 수행할 때 특별한 고려가 필요하다.

단위 테스트(Unit Testing)는 완벽한 예측, 양의 잔차와 음의 잔차, 다차원 출력(Multidimensional Output), 다양한 배치 크기(Batch Size) 및 극단적인 수치값을 포함해야 한다. 테스트는 손실값이 음이 아닌 상태로 유지되는지, 역방향 기울기(Backward Gradient)가 예상된 차원을 가지는지, 정규화 계수가 올바르게 적용되는지를 검증해야 한다. 빈 입력(Empty Input), 유효하지 않은 수치값(Invalid Numerical Value) 및 호환되지 않는 목표값 형상 역시 명확하게 정의된 검증 동작(Validation Behavior)을 통해 처리되어야 한다.

완전한 학습 파이프라인(Complete Training Pipeline)에서 MSE와 MAE는 신경망 아키텍처 및 최적화 알고리즘과 독립적으로 동작한다. 신경망은 순전파(Forward Propagation)를 통해 연속적인 예측값을 생성하고, 선택된 손실 함수는 예측값과 목표값 사이의 불일치 정도를 평가하며, 해당 손실 함수의 역방향 메서드는 기울기 전파(Gradient Propagation)를 시작한다. 이후 최적화 알고리즘은 계산된 매개변수 기울기(Parameter Gradient)를 사용하여 신경망의 학습 가능한 가중치(Trainable Weight)와 편향(Bias)을 갱신한다.

비교 실험(Comparative Experiment)은 각 손실 함수의 선택이 실제로 어떠한 결과를 초래하는지 보여줄 수 있다. 통제된 초기화(Controlled Initialization), 데이터 분할(Data Partition) 및 최적화 설정(Optimization Setting)을 사용하여 동일한 회귀 신경망을 학습하면 수렴과 예측 동작의 차이를 분석할 수 있다. 학습 과정에서 어떤 목적 함수를 사용했는지와 관계없이 평가에는 MSE와 MAE를 모두 포함하는 것이 바람직하다. 두 지표의 상호 보완적인 관점(Complementary Perspective)은 예측 오차의 서로 다른 특성을 드러내기 때문이다.

궁극적으로 MSE와 MAE는 처음부터 구현하는 신경망 프레임워크(From-Scratch Neural Network Framework)에서 회귀 목적 함수(Regression Objective)를 정의하기 위한 두 가지 서로 다른 접근 방식을 나타낸다. MSE는 이차 페널티를 통해 큰 오차를 강조하고 부드럽게 변화하는 기울기를 제공하는 반면, MAE는 선형 페널티를 적용하고 극단적인 관측값에 대한 더 높은 저항성을 제공한다. 이러한 손실 함수의 수학적 공식, 역방향 계산, 수치적 특성(Numerical Property) 및 구현 요구사항(Implementation Requirement)을 이해하는 것은 더욱 발전된 손실 함수와 사용자 정의 손실 함수(Custom Loss Function)를 개발하기 위한 기반을 형성한다.

## 04.02 Cross Entropy [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

교차 엔트로피(Cross-Entropy)는 목표 확률 분포(Target Probability Distribution)와 예측 확률 분포(Predicted Probability Distribution) 사이의 불일치 정도를 측정하기 위해 신경망(Neural Network)에서 사용되는 기본적인 손실 함수(Loss Function)이다. 교차 엔트로피는 서로 다른 범주에 적절한 확률을 할당하는 것을 목표로 하는 분류 문제(Classification Problem)에서 특히 중요하다. 수치적 거리(Numerical Distance)를 측정하는 회귀 손실 함수(Regression Loss Function)와 달리 교차 엔트로피는 확률적 예측(Probabilistic Prediction)의 품질을 평가한다.

신경망을 처음부터 구현(From Scratch)할 때 교차 엔트로피는 분류 출력(Classification Output)과 기울기 기반 최적화(Gradient-Based Optimization) 사이의 수학적 연결을 형성한다. 교차 엔트로피는 신경망에서 생성된 확률을 스칼라 학습 목적(Scalar Learning Objective)으로 변환하고, 역전파(Backpropagation)에 필요한 도함수(Derivative)를 제공한다. 이러한 관계를 이해하는 것은 사전 정의된 프레임워크 구성 요소(Predefined Framework Component)에 의존하지 않고 분류 모델(Classification Model)을 구축하는 데 필수적이다.

교차 엔트로피의 이론적 기반(Theoretical Foundation)은 정보 이론(Information Theory)에서 비롯된다. 정보 이론에서 교차 엔트로피는 하나의 확률 분포에서 발생하는 관측값을 다른 확률 분포를 사용하여 표현하는 데 필요한 기대 정보량(Expected Information)을 측정한다. 기계학습(Machine Learning)에 적용할 경우 목표 분포(Target Distribution)는 원하는 결과를 나타내며, 예측 분포(Predicted Distribution)는 이러한 결과에 대한 모델의 현재 이해를 나타낸다. 교차 엔트로피를 최소화하면 두 분포 사이의 일치도가 향상된다.

교차 엔트로피의 일반적인 수학적 공식(Mathematical Formulation)은 H(p, q) = −Σ pᵢ log(qᵢ)로 표현된다. 여기서 pᵢ는 특정 결과와 관련된 목표 확률(Target Probability)을 나타내며, qᵢ는 이에 대응하는 예측 확률(Predicted Probability)을 나타낸다. 로그 연산(Logarithmic Operation)은 중요한 목표 결과에 낮은 확률을 부여하는 예측에 더 큰 페널티(Penalty)를 할당한다. 신경망 구현에서는 일반적으로 자연로그(Natural Logarithm)를 사용하며, 손실값은 내트(Nat)라고 하는 단위로 표현된다.

교차 엔트로피는 엔트로피(Entropy) 및 쿨백-라이블러 발산(Kullback--Leibler Divergence, KL Divergence)과 밀접한 관련이 있다. 두 확률 분포 사이의 교차 엔트로피는 목표 분포의 엔트로피와 목표 분포 및 예측 분포 사이의 발산(Divergence)을 합한 값으로 표현할 수 있다. 목표값이 고정되어 있을 때 목표 엔트로피(Target Entropy)는 일정하게 유지되므로 교차 엔트로피를 최소화하는 것은 예측 분포에 대한 이러한 발산을 최소화하는 것과 동일하다.

이진 교차 엔트로피(Binary Cross-Entropy, BCE)는 두 가지 가능한 결과를 포함하는 분류 문제에서 일반적으로 사용된다. 신경망은 일반적으로 양성 클래스(Positive Class)의 가능성을 나타내는 단일 확률을 생성하며, 음성 클래스(Negative Class)의 확률은 1에서 해당 값을 빼는 방식으로 계산한다. 손실 함수는 두 가지 가능성을 모두 평가하고 관측된 이진 목표값(Binary Target)에 따라 예측에 페널티를 부여한다.

이진 교차 엔트로피의 수학적 표현(Mathematical Expression)은 L = −[y log(p) + (1 − y) log(1 − p)]로 나타낼 수 있다. 여기서 y는 목표값(Target Value)을 나타내며, p는 양성 클래스에 대한 예측 확률을 나타낸다. 목표값이 1이면 해당 표현은 예측 확률에 대한 음의 로그(Negative Logarithm)로 단순화된다. 목표값이 0이면 해당 표현은 예측된 음성 클래스 확률(Negative-Class Probability)에 대한 음의 로그로 단순화된다.

범주형 교차 엔트로피(Categorical Cross-Entropy, CCE)는 이러한 원리를 여러 개의 상호 배타적인 범주(Mutually Exclusive Category)를 포함하는 분류 문제로 확장한다. 신경망은 일반적으로 소프트맥스 활성화 함수(Softmax Activation Function)를 통해 사용 가능한 모든 클래스에 대한 확률 분포를 생성한다. 각각의 예측 확률은 특정 범주에 대한 모델의 신뢰도(Confidence)를 나타내며, 손실 함수는 전체 예측 분포가 목표 분포와 얼마나 일치하는지를 평가한다.

원-핫 인코딩 목표값(One-Hot Encoded Target)의 경우 범주형 교차 엔트로피는 각각의 목표 구성 요소(Target Component)에 대응하는 예측 확률의 로그를 곱하고, 계산된 결과에 음의 부호를 적용하여 합산하는 방식으로 계산된다. 정답 클래스(Correct Class)만 목표값 1을 가지므로 해당 표현은 정답 클래스에 할당된 확률의 음의 로그로 단순화된다. 이러한 특성은 정수형 클래스 인덱스(Integer Class Index)를 사용하는 효율적인 구현을 가능하게 한다.

교차 엔트로피의 로그 동작(Logarithmic Behavior)은 제곱 오차(Squared Error) 및 절대 오차(Absolute Error)와 구분되는 중요한 특성을 제공한다. 정답 클래스에 0.9의 확률을 할당하면 상대적으로 작은 손실이 발생하지만, 0.01의 확률을 할당하면 훨씬 더 큰 손실이 발생한다. 정답 클래스에 대한 예측 확률이 0에 가까워질수록 이론적인 손실값은 제한 없이 증가하며, 높은 신뢰도를 가지면서도 잘못된 예측(Confident Incorrect Prediction)에 강한 페널티를 부여한다.

교차 엔트로피는 원-핫 인코딩 레이블(One-Hot Encoded Label)뿐만 아니라 소프트 목표값(Soft Target)을 사용하는 학습도 지원한다. 소프트 목표값은 여러 범주에 걸쳐 확률을 분배하며, 불확실성(Uncertainty), 레이블 평활화(Label Smoothing) 또는 다른 모델로부터 전달된 지식(Knowledge Transfer)을 표현할 수 있다. 이러한 상황에서는 0이 아닌 확률을 가진 모든 목표 구성 요소가 손실 계산에 기여하므로 신경망은 가능한 결과들 사이의 더욱 세부적인 관계를 학습할 수 있다.

범주형 교차 엔트로피의 역방향 계산(Backward Computation)은 예측 확률에 대해 손실 함수를 미분하는 것에서 시작한다. 개별 클래스에 대한 도함수는 −yᵢ/pᵢ로 표현되며, 여기서 yᵢ는 목표 확률이고 pᵢ는 예측 확률이다. 샘플 배치(Batch of Samples)에 대해 평균 축소(Mean Reduction)를 적용하는 경우 순방향 계산(Forward Computation)과의 일관성을 유지하기 위해 해당 도함수를 배치 크기(Batch Size)로 추가적으로 나누어야 한다.

예측된 양성 클래스 확률에 대한 이진 교차 엔트로피의 도함수는 −y/p + (1 − y)/(1 − p)로 표현된다. 이러한 표현은 (p − y)/[p(1 − p)]로도 나타낼 수 있다. 확률이 0과 1 사이에 있을 때는 수학적으로 올바르지만, 양쪽 경계값(Boundary Value)에 가까워질수록 수치적인 문제가 발생할 수 있다. 특히 유한 정밀도 산술(Finite-Precision Arithmetic)로 인해 확률값이 정확하게 0 또는 1이 되는 경우 이러한 문제가 두드러진다.

모듈형 신경망 프레임워크(Modular Neural Network Framework)에서 교차 엔트로피는 일관된 순방향 및 역방향 인터페이스(Forward and Backward Interface)를 제공해야 한다. 순방향 메서드(Forward Method)는 구현 규약(Implementation Contract)에 따라 예측 확률 또는 로짓(Logit)을 대응하는 목표값과 함께 입력받는다. 역방향 메서드(Backward Method)는 동일한 입력 표현(Input Representation)에 대한 기울기를 반환한다. 이러한 표현 방식을 명확하게 정의하는 것은 잘못된 기울기 전파(Gradient Propagation)를 방지하는 데 필수적이다.

확률 기반 교차 엔트로피 구현(Probability-Based Cross-Entropy Implementation)은 입력값이 예상되는 수학적 제약조건(Mathematical Constraint)을 충족하는지 확인해야 한다. 이진 확률(Binary Probability)은 0에서 1까지의 구간에 있어야 하며, 범주형 확률(Categorical Probability)은 음이 아니고 클래스 차원(Class Dimension)에 대한 합계가 1이어야 한다. 유효하지 않은 클래스 인덱스, 호환되지 않는 차원 또는 잘못 정규화된 목표 분포를 방지하기 위해 목표값 표현(Target Representation)도 검증해야 한다.

수치적 안정성(Numerical Stability)은 교차 엔트로피를 처음부터 구현할 때 가장 중요한 고려사항 중 하나이다. 확률값 0에 대한 로그를 직접 계산하면 음의 무한대(Negative Infinity)가 발생하며, 이는 이후 곱셈(Multiplication) 또는 기울기 계산(Gradient Computation) 과정에서 정의되지 않은 값(Undefined Value)을 생성할 수 있다. 매우 작은 확률값은 확률 공간 도함수(Probability-Space Derivative)를 지나치게 크게 만들 수 있으므로 단순한 구현 방식은 수치적 불안정성(Numerical Instability)에 취약하다.

수치적 안정화(Numerical Stabilization)를 위한 일반적인 입문 접근 방식은 엡실론(Epsilon)이라고 하는 작은 양의 상수를 사용하여 예측 확률을 클리핑(Clipping)하는 것이다. 로그 연산을 수행하기 전에 확률값을 안전한 구간(Safe Interval)으로 제한한다. 클리핑은 정의되지 않은 로그값을 방지하지만 수치적 경계(Numerical Boundary) 부근에서 원래의 목적 함수를 변경한다. 따라서 정확한 도함수 일관성(Derivative Consistency)이 요구되는 경우 역방향 구현에서도 이러한 변경사항을 반영해야 한다.

더욱 신뢰할 수 있는 접근 방식은 명시적으로 계산된 확률이 아니라 로짓을 직접 사용하여 교차 엔트로피를 구성하는 것이다. 로짓은 신경망의 출력 계층(Output Layer)에서 생성되는 정규화되지 않은 점수(Unnormalized Score)이다. 적절한 활성화 변환(Activation Transformation)을 손실 계산과 결합함으로써 프레임워크는 불필요한 중간 확률 계산(Intermediate Probability Computation)을 방지하고, 순전파(Forward Propagation)와 역전파 과정 모두에서 더욱 높은 수치적 안정성을 확보할 수 있다.

다중 클래스 분류(Multiclass Classification)에서는 소프트맥스(Softmax)와 범주형 교차 엔트로피를 결합하면 특히 유용한 수학적 단순화(Mathematical Simplification)가 이루어진다. 각각의 로짓에 대한 결합 목적 함수(Combined Objective)의 도함수는 예측 확률과 대응하는 목표 확률 사이의 차이로 표현되며, 선택된 축소 계수(Reduction Factor)가 적용된다. 이러한 관계는 역전파 과정에서 전체 소프트맥스 야코비안 행렬(Softmax Jacobian Matrix)을 명시적으로 구성할 필요성을 제거한다.

시그모이드 활성화 함수(Sigmoid Activation Function)와 이진 교차 엔트로피를 결합할 때도 유사한 단순화가 발생한다. 원래 로짓에 대한 결합 손실 함수(Combined Loss Function)의 도함수는 예측된 양성 클래스 확률에서 목표값을 뺀 값으로 표현된다. 이러한 간결한 표현은 0 또는 1에 가까운 확률값으로 직접 나누는 연산을 방지한다. 따라서 안정적인 로짓 기반 공식(Logit-Based Formulation)은 독립적으로 구현된 확률 공간 연산(Probability-Space Operation)보다 실용적인 이점을 제공한다.

축소 전략(Reduction Strategy)은 학습 배치(Training Batch)에 포함된 개별 교차 엔트로피 값들을 어떻게 집계할 것인지를 결정한다. 평균 축소는 전체 기울기 규모(Gradient Scale)가 배치 크기에 의존하는 정도를 줄여주기 때문에 일반적으로 사용된다. 합계 축소(Sum Reduction)는 모든 샘플의 누적 기여도(Accumulated Contribution)를 유지하며, 축소되지 않은 표현(Unreduced Representation)은 샘플별 처리(Sample-Specific Processing)를 가능하게 한다. 선택된 축소 방식은 순방향 손실(Forward Loss)과 역방향 기울기(Backward Gradient)에 일관되게 반영되어야 한다.

교차 엔트로피는 서로 다른 학습 관측값에 서로 다른 수준의 중요도를 부여해야 하는 경우 클래스 가중치(Class Weight) 또는 샘플 가중치(Sample Weight)를 포함할 수 있다. 불균형 분류 문제(Imbalanced Classification Problem)에서는 상대적으로 적게 표현된 범주(Underrepresented Category)의 기여도를 증가시킴으로써 신경망이 해당 클래스와 관련된 특징(Feature)을 학습하도록 유도할 수 있다. 그러나 가중치 부여(Weighting)는 실질적인 학습 목적(Effective Learning Objective)을 변경하며, 확률 보정(Probability Calibration), 기울기 크기(Gradient Magnitude) 및 최적화 안정성(Optimization Stability)에 영향을 미칠 수 있다.

교차 엔트로피를 구현할 때는 다중 클래스 분류와 다중 레이블 분류(Multi-Label Classification)를 명확하게 구분해야 한다. 다중 클래스 분류는 각각의 샘플이 하나의 상호 배타적인 범주에 속한다고 가정하며, 일반적으로 소프트맥스와 범주형 교차 엔트로피를 사용한다. 다중 레이블 분류는 여러 범주가 동시에 존재할 수 있도록 허용하며, 일반적으로 시그모이드 기반 확률 모델링(Sigmoid-Based Probability Modeling)을 사용하여 각각의 출력에 독립적으로 이진 교차 엔트로피를 적용한다.

기울기 검사(Gradient Checking)는 수동으로 구현된 교차 엔트로피 함수의 정확성을 검증하기 위한 필수적인 절차이다. 역방향 메서드에서 얻은 해석적 도함수(Analytical Derivative)는 입력값에 작은 섭동(Perturbation)을 적용하여 추정한 수치적 도함수(Numerical Derivative)와 비교할 수 있다. 확률 기반 구현에서는 섭동이 유효한 수치적 정의역(Valid Numerical Domain) 내에 유지되어야 하며, 로짓 기반 구현은 일반적으로 기울기 검증(Gradient Verification)을 수행하기에 더욱 편리한 공간을 제공한다.

단위 테스트(Unit Testing)는 일반적인 조건, 높은 신뢰도를 가진 예측, 거의 균등한 확률 분포(Nearly Uniform Probability Distribution), 잘못된 분류 및 극단적인 입력값(Extreme Input Value)에서 교차 엔트로피를 평가해야 한다. 테스트는 계산된 손실이 알려진 수학적 결과와 일치하는지, 기울기가 예상된 차원을 가지는지, 지원되는 입력값에 대해 수치 연산(Numerical Operation)이 유한한 값을 유지하는지를 검증해야 한다. 서로 다른 목표값 형식(Target Format)과 축소 전략도 테스트해야 한다.

완전한 신경망 학습 파이프라인(Neural Network Training Pipeline)에서 교차 엔트로피는 확률적 예측과 매개변수 최적화(Parameter Optimization) 사이의 전환 지점(Transition Point) 역할을 수행한다. 순전파는 분류 점수(Classification Score)를 생성하고, 손실 함수는 이러한 점수와 목표 레이블(Target Label) 사이의 일치도를 평가하며, 역전파는 결과 기울기를 신경망 전체에 전달한다. 이후 최적화 알고리즘(Optimizer)은 연속적인 학습 반복(Training Iteration)을 통해 분류 목적 함수(Classification Objective)를 감소시키도록 학습 가능한 매개변수(Trainable Parameter)를 갱신한다.

교차 엔트로피는 분류 평가 지표(Classification Evaluation Metric)를 직접적으로 대체하는 것으로 해석해서는 안 된다. 교차 엔트로피의 감소가 반드시 분류 정확도(Classification Accuracy)의 즉각적인 증가로 이어지는 것은 아니다. 이는 손실 함수가 예측 신뢰도(Prediction Confidence)의 변화에도 반응하기 때문이다. 교차 엔트로피와 함께 정확도(Accuracy), 정밀도(Precision), 재현율(Recall) 및 기타 적절한 평가 지표를 모니터링하면 분류 성능(Classification Performance)과 학습 동작(Learning Behavior)을 더욱 종합적으로 이해할 수 있다.

궁극적으로 교차 엔트로피는 확률적 분류 모델(Probabilistic Classification Model)을 학습하기 위한 수학적 기반을 갖추고 계산적으로 효과적인 목적 함수를 제공한다. 처음부터 구현하는 신경망 프레임워크(From-Scratch Neural Network Framework)에서 교차 엔트로피를 구현하려면 목표값 표현, 로그 연산, 기울기 유도(Gradient Derivation), 축소 규칙(Reduction Convention) 및 수치적 안정성을 신중하게 고려해야 한다. 이러한 원칙은 최적화된 소프트맥스 및 교차 엔트로피 통합(Optimized Softmax and Cross-Entropy Integration), 사용자 정의 분류 목적 함수(Custom Classification Objective), 그리고 신뢰할 수 있는 기울기 기반 최적화를 위한 기반을 형성한다.

## 04.03 Softmax with CE Optimization [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

소프트맥스 활성화 함수(Softmax Activation Function)와 교차 엔트로피 손실 함수(Cross-Entropy Loss Function)의 통합은 신경망 분류(Neural Network Classification)에서 가장 중요한 계산 최적화(Computational Optimization) 중 하나이다. 소프트맥스와 교차 엔트로피는 독립적인 연산으로 구현할 수 있지만, 하나의 통합 계산 구성 요소(Unified Computational Component)로 결합하면 수치적 안정성(Numerical Stability)이 향상되고, 기울기 계산(Gradient Computation)이 단순화되며, 학습 과정에서 불필요한 계산 오버헤드(Computational Overhead)가 감소한다.

처음부터 구현하는 신경망(From-Scratch Neural Network)에서 최종 선형 계층(Final Linear Layer)은 일반적으로 로짓(Logit)이라고 하는 정규화되지 않은 수치적 점수(Unnormalized Numerical Score)의 벡터를 생성한다. 이러한 점수는 양수 또는 음수 값을 포함할 수 있으며, 확률을 직접적으로 나타내지는 않는다. 소프트맥스 함수(Softmax Function)는 로짓을 정규화된 확률 분포(Normalized Probability Distribution)로 변환하며, 범주형 교차 엔트로피(Categorical Cross-Entropy)는 해당 분포와 목표 레이블(Target Label) 사이의 일치도를 평가한다.

개별 클래스에 대한 소프트맥스의 수학적 공식(Mathematical Formulation)은 pᵢ = exp(zᵢ)/Σⱼ exp(zⱼ)로 표현된다. 여기서 zᵢ는 클래스 i에 해당하는 로짓을 나타내고, pᵢ는 해당 클래스의 예측 확률(Predicted Probability)을 나타낸다. 지수 연산(Exponential Operation)은 확률값이 양수가 되도록 보장하며, 지수값의 합으로 나누는 연산은 모든 클래스 확률의 합이 1이 되도록 보장한다. 이러한 변환은 상호 배타적인 다중 클래스 분류(Mutually Exclusive Multiclass Classification)를 지원한다.

범주형 교차 엔트로피는 이후 L = −Σᵢ yᵢ log(pᵢ)라는 표현을 사용하여 확률 분포를 평가한다. 여기서 yᵢ는 클래스 i에 해당하는 목표 확률(Target Probability)을 나타낸다. 원-핫 인코딩 목표값(One-Hot Encoded Target)의 경우 이러한 표현은 정답 클래스(Correct Class)에 할당된 확률의 음의 로그(Negative Logarithm)로 단순화된다. 이러한 목적 함수(Objective Function)를 최소화하면 신경망이 원하는 범주에 더 높은 확률을 할당하도록 유도할 수 있다.

직관적인 구현 방식(Straightforward Implementation)은 먼저 소프트맥스 확률을 계산한 다음, 이를 별도의 교차 엔트로피 함수에 전달하는 것이다. 이러한 접근 방식은 정확한 산술 연산(Exact Arithmetic)에서는 수학적으로 유효하지만, 유한 정밀도 계산(Finite-Precision Computation)에서는 상당한 수치적 위험을 발생시킨다. 큰 양의 로짓은 지수 오버플로(Exponential Overflow)를 발생시킬 수 있으며, 큰 음의 로짓은 언더플로(Underflow)를 발생시켜 유효하지 않은 확률 분포와 정의되지 않은 손실값(Undefined Loss Value)을 생성할 수 있다.

예를 들어, 1000, 1001 및 1002라는 값을 가진 로짓을 생성하는 분류 모델(Classification Model)을 고려할 수 있다. 이러한 값에 지수 함수(Exponential Function)를 직접 적용하면 표준 부동소수점 데이터 유형(Standard Floating-Point Data Type)이 표현할 수 있는 범위를 초과한다. 그 결과 발생하는 무한대 값(Infinite Value)은 확률 정규화(Probability Normalization) 과정에서 정의되지 않은 나눗셈(Undefined Division)을 유발할 수 있다. 이는 해당 수학적 확률 분포 자체가 명확하게 정의되어 있음에도 발생하는 문제이다.

소프트맥스의 수치적 안정성은 상수 이동에 대한 불변성(Invariance to Constant Shifts)을 활용하여 향상시킬 수 있다. 모든 로짓에서 동일한 상수를 빼더라도 정규화 과정에서 해당 지수 계수(Exponential Factor)가 상쇄되므로 결과 확률 분포는 변경되지 않는다. 최댓값 로짓(Maximum Logit)을 이러한 상수로 선택하면 이동된 모든 로짓(Shifted Logit)이 양수가 아닌 값을 가지며, 가장 큰 지수값이 정확하게 1이 되도록 보장할 수 있다.

따라서 수치적으로 안정적인 소프트맥스 표현(Numerically Stable Softmax Expression)은 pᵢ = exp(zᵢ − m)/Σⱼ exp(zⱼ − m)으로 나타낼 수 있다. 여기서 m은 해당 샘플 내에서 가장 큰 로짓을 나타낸다. 이러한 변환은 유한한 로짓(Finite Logit)에 대한 지수 오버플로를 방지하고, 분모(Denominator)에 적어도 하나의 1과 동일한 양의 기여값이 포함되도록 보장한다. 매우 작은 지수값은 여전히 언더플로를 발생시킬 수 있지만, 정규화 연산은 유효하게 유지된다.

최댓값 차감(Maximum Subtraction)은 소프트맥스를 안정화하지만, 계산된 확률로부터 교차 엔트로피를 독립적으로 계산하는 방식은 여전히 수치적 문제를 발생시킬 수 있다. 충분히 작은 확률값은 유한 정밀도 산술(Finite-Precision Arithmetic)에서 정확하게 0이 될 수 있으며, 이로 인해 해당 확률의 로그가 음의 무한대(Negative Infinity)가 된다. 따라서 안정적인 소프트맥스 구현만으로는 수치적으로 안정적인 교차 엔트로피 계산(Numerically Stable Cross-Entropy Computation)을 보장할 수 없다.

더욱 효과적인 해결 방법은 원래의 로짓으로부터 교차 엔트로피 표현을 직접 유도하는 것이다. 교차 엔트로피 공식에 소프트맥스 정의(Softmax Definition)를 대입하면 명시적으로 정규화된 확률의 로그를 계산할 필요가 없어진다. 정규화된 목표 분포(Normalized Target Distribution)의 경우 결합 목적 함수(Combined Objective)는 로짓의 지수값을 합산한 후 로그를 취한 값에서 목표값으로 가중된 로짓의 합(Target-Weighted Sum of Logits)을 뺀 형태가 된다.

결합 표현(Combined Expression)은 L = log(Σⱼ exp(zⱼ)) − Σᵢ yᵢzᵢ로 나타낼 수 있다. 원-핫 인코딩 목표값의 경우 두 번째 항은 정답 클래스에 해당하는 로짓으로 단순화된다. 이러한 공식은 분류 목적 함수(Classification Objective)와 신경망의 원시 출력값(Raw Network Output) 사이의 직접적인 관계를 형성하며, 통합 소프트맥스 및 교차 엔트로피 손실 구성 요소(Unified Softmax and Cross-Entropy Loss Component)를 구현하기 위한 수학적 기반을 제공한다.

로그 합 지수 연산(Log-Sum-Exp Operation, LSE)은 결합 표현의 첫 번째 항을 수치적으로 안정하게 계산하기 위한 방법을 제공한다. 이는 log(Σⱼ exp(zⱼ)) = m + log(Σⱼ exp(zⱼ − m))으로 표현할 수 있으며, 여기서 m은 최댓값 로짓이다. 최댓값을 차감한 이후에만 지수 연산을 수행함으로써 이러한 변환은 원래 목적 함수의 수학적 동등성(Mathematical Equivalence)을 유지하면서 오버플로를 방지한다.

클래스 k에 해당하는 원-핫 인코딩 목표값의 경우 안정적인 손실 함수는 L = log(Σⱼ exp(zⱼ − m)) − (zₖ − m)으로 표현할 수 있다. 전체 표현을 이동된 로짓만을 사용하여 계산하면 큰 수치값 사이에서 발생하는 불필요한 수치적 상쇄(Numerical Cancellation)도 감소시킬 수 있다. 이러한 접근 방식은 정답 클래스의 예측 확률이 명시적으로 표현할 수 없을 정도로 작은 경우에도 효과적으로 동작한다.

역방향 계산(Backward Computation)은 소프트맥스와 교차 엔트로피를 결합할 때 얻을 수 있는 또 다른 주요 이점이다. 두 연산을 독립적으로 구현하면 소프트맥스는 모든 출력 확률(Output Probability)과 모든 입력 로짓(Input Logit) 사이의 관계를 고려해야 한다. 각각의 확률은 정규화 분모(Normalization Denominator)를 통해 모든 로짓에 의존하므로, 해당 도함수(Derivative)는 일반적으로 단순한 원소별 곱셈(Element-Wise Multiplication)으로 표현할 수 없다.

소프트맥스의 도함수는 입력 로짓에 대한 출력 확률의 모든 편도함수(Partial Derivative)를 포함하는 야코비안 행렬(Jacobian Matrix)로 표현된다. 각각의 행렬 원소는 ∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ)로 나타낼 수 있으며, 여기서 δᵢⱼ는 크로네커 델타(Kronecker Delta)이다. 이러한 행렬을 명시적으로 구성하면 클래스 개수에 비례하여 이차적으로 증가하는 저장 공간과 계산량(Quadratic Storage and Computation)이 필요하므로 대규모 분류 문제(Large-Scale Classification Problem)에서는 비효율적이다.

범주형 교차 엔트로피를 소프트맥스와 결합하면 연쇄 법칙(Chain Rule)을 통해 상당한 수학적 단순화(Mathematical Simplification)가 이루어진다. 정규화된 목표 분포의 경우 개별 로짓에 대한 결합 손실 함수(Combined Loss Function)의 도함수는 ∂L/∂zᵢ = pᵢ − yᵢ가 된다. 이러한 표현은 소프트맥스 야코비안(Softmax Jacobian)을 명시적으로 구성하거나 작은 확률값으로 나누는 연산 없이도 두 연산의 수학적 효과를 모두 반영한다.

단순화된 기울기(Simplified Gradient)는 분류 학습(Classification Learning)에 대한 직관적인 해석을 제공한다. 정답 클래스의 경우 기울기는 예측 확률에서 1을 뺀 값이며, 경사 하강법(Gradient Descent) 과정에서 해당 로짓이 증가하도록 유도한다. 오답 클래스(Incorrect Class)의 경우 기울기는 해당 클래스의 예측 확률과 동일하며, 해당 로짓이 감소하도록 유도한다. 따라서 각각의 보정 신호(Corrective Signal)의 크기는 예측 확률과 원하는 확률 사이의 불일치 정도를 반영한다.

B개의 샘플을 포함하는 배치(Batch)에 대해 평균 축소(Mean Reduction)를 적용하면 각각의 샘플 및 클래스에 대한 결합 기울기(Combined Gradient)는 (pᵢ − yᵢ)/B가 된다. 정규화 계수(Normalization Factor)는 순방향 계산(Forward Computation)에서 사용한 축소 방식(Reduction Method)과 정확하게 일치해야 한다. 순방향 목적 함수가 샘플에 대해서만 평균을 계산하는 경우 배치 크기(Batch Size)뿐만 아니라 클래스 개수로 추가적으로 나누면 기울기의 크기가 잘못 조정된다.

NumPy 기반 신경망 프레임워크(NumPy-Based Neural Network Framework)에서 결합 손실 함수는 순방향 인터페이스(Forward Interface)를 통해 원시 로짓(Raw Logit)과 목표 레이블을 입력받아야 한다. 구현 과정에서는 각 샘플에 대해 독립적으로 최댓값 로짓을 계산하고, 이동된 로짓을 구성하며, 안정적인 로그 합 지수 표현(Stable Log-Sum-Exp Expression)을 평가한다. 이후 계산된 샘플별 손실값(Per-Sample Loss Value)은 설정된 축소 전략(Reduction Strategy)에 따라 집계된다.

순방향 메서드(Forward Method)는 역방향 계산에 필요한 정규화된 확률과 목표값 표현(Target Representation)을 캐싱(Caching)할 수 있다. 대안적으로 확률을 재구성할 수 있는 이동된 로짓과 정규화 값(Normalization Value)을 유지할 수도 있다. 확률 캐싱(Probability Caching)은 반복적인 지수 계산을 감소시키는 반면, 확률 재계산(Probability Recomputation)은 주변 계산 아키텍처(Computational Architecture)가 이러한 전략을 지원하는 경우 지속적으로 유지해야 하는 메모리 요구량(Persistent Memory Requirement)을 감소시킬 수 있다.

정수형 클래스 인덱스(Integer Class Index)는 범주형 목표값(Categorical Target)을 효율적으로 표현하는 방법을 제공한다. 완전한 원-핫 인코딩 행렬(One-Hot Encoded Matrix)을 구성하는 대신 순방향 메서드는 각각의 샘플에 대해 정답 클래스 로짓을 직접 추출할 수 있다. 역방향 계산 과정에서는 예측 확률 행렬(Predicted Probability Matrix)을 복사하고, 각 목표 클래스에 해당하는 원소에서 1을 뺀 다음 적절한 축소 계수(Reduction Factor)를 적용할 수 있다.

벡터화(Vectorization)는 효율적인 배치 수준 계산(Batch-Level Computation)을 달성하는 데 필수적이다. NumPy 연산은 명시적인 Python 반복문(Python Loop)을 사용하지 않고도 전체 배치에 대한 최댓값, 지수값, 정규화 계수 및 목표값별 손실(Target-Specific Loss)을 계산할 수 있다. 축소 연산(Reduction Operation) 과정에서 클래스 차원(Class Dimension)을 유지하면 올바른 브로드캐스팅(Broadcasting)이 가능하며, 형상 관련 구현 오류(Shape-Related Implementation Error)의 위험을 감소시킬 수 있다.

B개의 샘플과 C개의 클래스로 구성된 배치에서 각 샘플에 대한 별도의 소프트맥스 야코비안을 명시적으로 구성하면 B × C²에 비례하는 저장 공간이 필요하다. 결합 소프트맥스 및 교차 엔트로피 기울기(Combined Softmax and Cross-Entropy Gradient)는 B × C개의 원소를 포함하는 확률 행렬에 대한 원소별 연산(Element-Wise Operation)만을 필요로 한다. 독립적인 소프트맥스 역방향 메서드(Softmax Backward Method) 역시 명시적인 야코비안 구성을 방지할 수 있지만, 결합 공식은 여전히 더 단순하고 수치적으로 안정적이다.

통합 공식(Unified Formulation)은 임의적인 확률 클리핑(Probability Clipping)의 필요성도 감소시킨다. 확률 기반 교차 엔트로피 구현(Probability-Based Cross-Entropy Implementation)은 확률값 0에 대한 로그 계산을 방지하기 위해 작은 엡실론(Epsilon) 값을 자주 도입한다. 이러한 접근 방식은 정의되지 않은 로그값을 방지하지만, 확률 경계(Probability Boundary) 부근에서 목적 함수를 변경한다. 로짓 기반 공식(Logit-Based Formulation)은 인위적인 최소 확률(Artificial Minimum Probability)을 도입하지 않고도 의도된 교차 엔트로피 표현을 유지한다.

수치적으로 안정적인 변환(Numerically Stable Transformation)을 사용하더라도 데이터 유형 선택(Data Type Selection)은 여전히 중요하다. 저정밀도 표현(Low-Precision Representation)은 지수 연산, 합산 또는 뺄셈 과정에서 반올림 오차(Rounding Error)를 발생시킬 수 있다. 혼합 정밀도 계산(Mixed-Precision Computation)을 구현할 때 수치적으로 민감한 손실 연산(Sensitive Loss Operation)은 고정밀도 산술(High-Precision Arithmetic)을 사용하여 평가할 수 있으며, 계산된 기울기는 주변 학습 프레임워크(Training Framework)에서 요구하는 수치 표현으로 변환할 수 있다.

결합 손실 인터페이스(Combined Loss Interface)는 로짓과 확률을 명확하게 구분해야 한다. 소프트맥스 정규화(Softmax Normalization)가 이미 손실 계산에 포함되어 있으므로 출력 계층(Output Layer)에 별도의 소프트맥스 활성화 함수를 적용하면 의도하지 않은 두 번째 변환이 발생한다. 따라서 이러한 통합 목적 함수(Unified Objective)를 사용하는 분류 신경망은 학습 과정에서 원시 로짓을 출력해야 하며, 추론(Inference) 또는 평가(Evaluation)에 필요한 경우 확률을 별도로 계산해야 한다.

목표값 검증(Target Validation)은 정수형 클래스 인덱스가 지원되는 클래스 범위(Class Range) 내에 있는지, 목표 레이블의 개수가 배치 크기와 일치하는지를 확인해야 한다. 확률 분포를 목표값으로 허용하는 경우 각 원소는 음이 아니어야 하며, 전체 원소의 합은 적절한 수치적 허용 오차(Numerical Tolerance) 범위 내에서 1과 동일해야 한다. 이러한 검사는 단순화된 기울기 공식(Simplified Gradient Formulation)에 필요한 수학적 가정(Mathematical Assumption)을 유지한다.

기울기 검사(Gradient Checking)는 결합 구현(Combined Implementation)을 검증하기 위한 체계적인 방법을 제공한다. 개별 로짓에 작은 양의 섭동(Positive Perturbation)과 음의 섭동(Negative Perturbation)을 적용하고, 이에 따른 손실값의 차이를 사용하여 수치적 도함수(Numerical Derivative)를 근사할 수 있다. 이러한 추정값은 설정된 축소 방식을 적용한 이후의 해석적 기울기(Analytical Gradient)인 pᵢ − yᵢ와 일치해야 하며, 이를 통해 순방향 계산과 역방향 계산이 수학적으로 일관된다는 근거를 확보할 수 있다.

수치적 안정성 테스트(Numerical Stability Test)는 극단적으로 큰 양의 로짓, 극단적으로 작은 음의 로짓, 동일한 로짓 및 정답 클래스가 경쟁 클래스(Competing Class)보다 상당히 낮은 점수를 할당받는 경우를 포함해야 한다. 구현은 수학적 결과를 수치적으로 표현할 수 있는 경우 유한한 손실값(Finite Loss Value)과 기울기를 생성해야 한다. 또한 모든 로짓에 동일한 상수를 더하더라도 계산된 목적 함수가 변경되지 않는지 검증해야 한다.

완전한 학습 파이프라인(Complete Training Pipeline)에서 결합 소프트맥스 및 교차 엔트로피 구성 요소는 최종 선형 계층으로부터 로짓을 입력받고 스칼라 분류 손실(Scalar Classification Loss)을 반환한다. 해당 역방향 메서드(Backward Method)는 이러한 로짓에 대한 기울기를 직접 생성하여 이전 계층(Preceding Layer)을 통해 즉시 전파할 수 있도록 한다. 이후 최적화 알고리즘(Optimizer)은 누적된 기울기(Accumulated Gradient)를 사용하여 신경망 매개변수(Network Parameter)를 갱신한다.

궁극적으로 소프트맥스와 교차 엔트로피의 최적화(Softmax with Cross-Entropy Optimization)는 수학적 재구성(Mathematical Reformulation)이 처음부터 구현하는 신경망 프레임워크(From-Scratch Neural Network Framework)의 신뢰성(Reliability)과 효율성(Efficiency)을 어떻게 향상시킬 수 있는지를 보여준다. 최댓값 차감, 안정적인 로그 합 지수 계산(Stable Log-Sum-Exp Computation), 벡터화 연산(Vectorized Operation) 및 단순화된 기울기 유도(Simplified Gradient Derivation)는 강건한 분류 손실 구성 요소(Robust Classification Loss Component)를 형성한다. 이러한 원칙은 사용자 정의 손실 함수(Custom Loss Function)를 설계하고 고급 최적화 알고리즘(Advanced Optimization Algorithm)을 통합하기 위한 기반도 제공한다.

## 04.04 Custom Loss Function [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

사용자 정의 손실 함수(Custom Loss Function)는 신경망(Neural Network)이 기존의 회귀 및 분류 기준(Regression and Classification Criteria)을 넘어서는 목적 함수를 최적화할 수 있도록 한다. 평균 제곱 오차(Mean Squared Error)와 교차 엔트로피(Cross-Entropy) 같은 표준 손실 함수(Standard Loss Function)는 많은 응용 분야에 적합하지만, 특수한 학습 문제(Specialized Learning Problem)에서는 특정 운영 요구사항(Operational Requirement)을 반영하기 위한 추가적인 제약조건(Constraint), 작업별 페널티(Task-Specific Penalty) 또는 여러 목적 함수의 결합(Combination of Multiple Objectives)이 필요한 경우가 많다.

신경망을 처음부터 구현(From Scratch)할 때 사용자 정의 손실 함수를 개발하려면 수학적 공식(Mathematical Formulation)과 계산 구현(Computational Implementation)을 모두 이해해야 한다. 손실 함수는 모델 출력(Model Output)과 원하는 결과(Desired Outcome) 사이의 불일치 정도를 정량화하는 동시에 신경망 전체에 전파할 수 있는 기울기(Gradient)를 제공해야 한다. 이러한 두 가지 역할은 신뢰할 수 있는 사용자 정의 학습 목적 함수(Custom Learning Objective)의 기반을 형성한다.

설계 과정(Design Process)은 신경망이 학습해야 하는 동작을 식별하는 것에서 시작한다. 회귀 모델(Regression Model)은 과대 추정(Overestimation)보다 과소 추정(Underestimation)에 더 큰 페널티를 요구할 수 있으며, 분류 모델(Classification Model)은 특정 범주를 더욱 강조해야 할 수 있다. 이러한 요구사항을 수학적 목적 함수(Mathematical Objective)로 변환하면 최적화 과정(Optimization Process)이 일반적인 오차 측정(Generic Error Measurement)에만 의존하지 않고 실제 응용 분야의 우선순위(Application Priority)를 반영하도록 보장할 수 있다.

사용자 정의 손실 함수는 일반적으로 학습 배치(Training Batch) 내에서 전체 예측 품질(Prediction Quality)을 나타내는 스칼라 값(Scalar Value)을 생성해야 한다. 이러한 스칼라 값은 기울기 기반 최적화 알고리즘(Gradient-Based Optimization Algorithm)을 위한 공통 목적 함수를 제공한다. 개별 샘플이나 출력 원소(Output Element)가 각각의 오차값을 생성할 수 있지만, 적절한 축소 전략(Reduction Strategy)은 의도된 상대적 중요도(Relative Importance)를 유지하면서 이러한 기여도를 집계해야 한다.

미분 가능성(Differentiability)은 사용자 정의 학습 목적 함수를 설계할 때 중요한 고려사항이다. 기울기 기반 최적화는 신경망 출력에 대한 손실 함수의 도함수(Derivative)를 필요로 하며, 간접적으로는 학습 가능한 매개변수(Trainable Parameter)에 대한 도함수도 필요로 한다. 함수가 미분 불가능한 연산(Non-Differentiable Operation)을 포함하는 경우 의미 있고 계산적으로 일관된 학습 과정(Computationally Consistent Learning Process)을 유지하기 위해 적절한 부분기울기(Subgradient) 또는 미분 가능한 근사(Differentiable Approximation)를 도입할 수 있다.

모듈형 구현(Modular Implementation)은 사용자 정의 손실 함수에 대한 일관된 인터페이스(Consistent Interface)를 정의해야 한다. 순방향 메서드(Forward Method)는 예측값, 목표값 및 목적 함수에 필요한 추가 정보를 입력받으며, 역방향 메서드(Backward Method)는 미분 가능한 입력값(Differentiable Input)에 대한 기울기를 반환한다. 이러한 역할 분리(Separation of Responsibilities)를 통해 학습 아키텍처(Training Architecture)를 수정하지 않고도 사용자 정의 목적 함수를 기존 신경망 계층(Network Layer), 계산 그래프(Computation Graph) 및 최적화 알고리즘(Optimization Algorithm)과 통합할 수 있다.

사용자 정의 손실 함수의 수학적 유도(Mathematical Derivation)는 계산 연산을 구현하기 전에 완료되어야 한다. 각각의 중간 표현(Intermediate Expression)이 최종 도함수(Final Derivative)에 어떻게 기여하는지를 분석해야 한다. 연쇄 법칙(Chain Rule)을 체계적으로 적용하면 역방향 계산(Backward Computation)이 순방향 목적 함수(Forward Objective)를 정확하게 표현하도록 보장할 수 있으며, 잘못된 매개변수 갱신(Parameter Update)이나 불안정한 학습 동작(Unstable Training Behavior)을 유발할 수 있는 불일치를 방지할 수 있다.

가중 평균 제곱 오차(Weighted Mean Squared Error)는 사용자 정의 회귀 목적 함수(Customized Regression Objective)의 간단한 예시를 제공한다. 수학적 표현은 L = Σᵢ wᵢ(ŷᵢ − yᵢ)²/Σᵢ wᵢ로 나타낼 수 있으며, 여기서 wᵢ는 음이 아닌 중요도 가중치(Nonnegative Importance Weight)를 나타낸다. 이러한 공식은 가중치의 합이 0보다 크다는 조건하에서 특정 관측값(Observation)이나 출력 차원(Output Dimension)이 전체 목적 함수에 더욱 강하게 기여하도록 한다.

가중치가 예측값에 대해 상수로 유지되는 경우 가중 평균 제곱 오차의 도함수는 2wᵢ(ŷᵢ − yᵢ)/Σⱼ wⱼ가 된다. 역방향 구현(Backward Implementation)은 순방향 계산(Forward Computation)에서 사용된 것과 동일한 정규화 계수(Normalization Factor)를 유지해야 한다. 가중치가 모델 출력에 의존하는 경우 프레임워크가 기울기 전파(Gradient Propagation) 과정에서 해당 가중치를 명시적으로 상수로 처리하지 않는 한, 가중치 자체의 도함수도 고려해야 한다.

비대칭 손실 함수(Asymmetric Loss Function)는 양의 예측 오차(Positive Prediction Error)와 음의 예측 오차(Negative Prediction Error)가 서로 다른 결과를 초래하는 경우에 유용하다. 예를 들어, 산업 시스템(Industrial System)의 잔여 용량(Remaining Capacity)을 과소 추정하는 것은 과대 추정하는 것과 서로 다른 운영 비용(Operational Cost)을 발생시킬 수 있다. 비대칭 제곱 오차(Asymmetric Squared Error)는 양의 잔차(Positive Residual)와 음의 잔차(Negative Residual)에 서로 다른 계수(Coefficient)를 적용하여 신경망이 지정된 비용 관계(Cost Relationship)를 반영하는 예측을 학습하도록 유도할 수 있다.

후버 손실 함수(Huber Loss)는 평균 제곱 오차와 평균 절대 오차(Mean Absolute Error)의 바람직한 특성을 결합한 사용자 정의 목적 함수의 또 다른 예시를 제공한다. 후버 손실 함수는 작은 잔차에 이차 페널티(Quadratic Penalty)를 적용하고, 큰 잔차에는 선형 페널티(Linear Penalty)를 적용한다. 양의 임계값(Positive Threshold)은 이러한 영역 사이의 전환을 결정하며, 정확한 예측값 주변에서 부드러운 최적화(Smooth Optimization)를 유지하면서 극단적인 오차(Extreme Error)에 대한 민감도(Sensitivity)를 감소시킬 수 있도록 한다.

잔차 r과 임계값 δ에 대해 후버 손실 함수는 잔차의 절댓값(Absolute Value)이 δ를 초과하지 않을 때 0.5r²가 되며, 그 외의 경우에는 δ(\|r\| − 0.5δ)가 된다. 도함수는 이차 영역(Quadratic Region) 내에서는 r과 동일하고, 해당 영역 외부에서는 δ에 r의 부호(Sign)를 곱한 값과 동일하다. 손실 함수와 일차 도함수(First Derivative)는 모두 전환 지점(Transition Point)에서 연속성(Continuity)을 유지하므로 강건한 회귀 최적화(Robust Regression Optimization)에 적합하다.

사용자 정의 분류 목적 함수(Custom Classification Objective)는 추가적인 가중치 부여 메커니즘(Weighting Mechanism)을 통해 기존의 교차 엔트로피를 확장할 수도 있다. 예를 들어, 초점 손실 함수(Focal Loss)는 쉽게 분류되는 샘플(Easily Classified Sample)의 상대적 기여도를 감소시키고 어려운 관측값(Difficult Observation)을 강조한다. 이러한 동작은 쉽게 인식할 수 있는 다수의 샘플이 전체 학습 목적 함수를 지배할 수 있는 분류(Classification) 및 객체 검출(Object Detection) 문제에서 특히 유용하다.

정답 클래스 확률(Correct-Class Probability) pₜ에 대해 초점 손실 함수는 L = −αₜ(1 − pₜ)ᵞ log(pₜ)로 표현할 수 있다. 여기서 αₜ는 클래스 가중치 부여(Class Weighting)를 제어하고, γ는 음이 아닌 초점 매개변수(Nonnegative Focusing Parameter)를 나타낸다. γ가 0이면 해당 표현은 가중 교차 엔트로피(Weighted Cross-Entropy)로 단순화된다. γ를 증가시키면 높은 신뢰도를 가진 올바른 예측(High-Confidence Correct Prediction)의 기여도가 감소하여 어려운 샘플이 최적화 과정에 상대적으로 더 큰 영향력을 행사할 수 있다.

초점 손실 함수의 역방향 계산은 로그 교차 엔트로피 항(Logarithmic Cross-Entropy Term)과 확률 의존적 초점 계수(Probability-Dependent Focusing Factor)를 모두 고려해야 한다. 일반적인 교차 엔트로피 기울기에 초점 계수를 단순히 곱하는 것만으로는 일반적으로 올바른 도함수를 얻을 수 없다. 이러한 예시는 사용자 정의 손실 함수를 구현할 때 기존 기울기 표현(Gradient Expression)을 비체계적으로 수정하는 대신 완전한 해석적 유도(Analytical Derivation)가 필요한 이유를 보여준다.

복합 손실 함수(Composite Loss Function)는 여러 목적 함수를 하나의 최적화 기준(Optimization Criterion)으로 결합한다. 일반적인 공식은 L_total = Σₖ λₖLₖ로 표현할 수 있으며, 여기서 Lₖ는 개별 손실 구성 요소(Individual Loss Component)를 나타내고 λₖ는 이에 대응하는 계수를 나타낸다. 이러한 접근 방식은 공유 신경망(Shared Neural Network)이 분류, 회귀, 재구성(Reconstruction) 또는 기타 관련 예측 작업(Prediction Task)을 동시에 수행해야 하는 다중 작업 학습(Multitask Learning)에서 자주 사용된다.

복합 목적 함수(Composite Objective)의 기울기는 개별 구성 요소의 가중 기울기(Weighted Gradient)를 합산함으로써 얻을 수 있다. 여러 목적 함수가 공유 신경망 매개변수(Shared Network Parameter)에 의존하는 경우 역전파(Backpropagation) 과정에서 각각의 기여도가 올바르게 누적되어야 한다. 계산 그래프 또는 수동 기울기 누적 메커니즘(Manual Gradient Accumulation Mechanism)은 하나의 목적 함수가 다른 목적 함수에서 생성된 기울기를 덮어쓰지 않도록 이러한 기여도를 유지해야 한다.

여러 손실 구성 요소의 균형 조정(Loss Component Balancing)은 서로 다른 목적 함수가 상당히 다른 수치적 규모(Numerical Scale)에서 동작할 수 있기 때문에 신중한 고려가 필요하다. 두 작업이 동일하게 중요하더라도 회귀 손실(Regression Loss)은 분류 손실(Classification Loss)보다 훨씬 큰 값을 생성할 수 있다. 적절한 계수 선택(Coefficient Selection), 개별 목적 함수의 정규화(Objective Normalization) 및 기울기 크기(Gradient Magnitude)의 모니터링은 하나의 작업이 공유 최적화 과정(Shared Optimization Process)을 지배하는 것을 방지하는 데 도움이 된다.

정규화 항(Regularization Term)도 사용자 정의 학습 목적 함수에 통합할 수 있다. 예를 들어, 지나치게 큰 매개변수 값을 억제하기 위해 기본 예측 손실(Primary Prediction Loss)에 L2 정규화 페널티(L2 Regularization Penalty)를 추가할 수 있다. 페널티가 가중치 제곱의 합에 λ/2를 곱한 값으로 정의되는 경우, 포함된 각각의 가중치에 대한 도함수는 해당 가중치에 λ를 곱한 값이 된다. 이러한 값은 대응하는 매개변수 기울기(Parameter Gradient)에 추가되어야 한다.

도메인 특화 제약조건(Domain-Specific Constraint)은 사용자 정의 손실 함수 설계를 위한 추가적인 기회를 제공한다. 로봇공학(Robotics), 물리 모델링(Physical Modeling) 또는 산업 검사(Industrial Inspection)에 사용되는 신경망은 기하학적 관계(Geometric Relationship), 물리적 경계(Physical Boundary) 또는 일관성 요구사항(Consistency Requirement)을 준수해야 할 수 있다. 미분 가능한 페널티 항(Differentiable Penalty Term)은 예측값이 이러한 조건을 충족하도록 유도할 수 있지만, 소프트 페널티(Soft Penalty)를 최소화하는 것이 반드시 모든 제약조건의 충족을 보장하는 것은 아니다.

NumPy 기반 구현(NumPy-Based Implementation)에서 사용자 정의 손실 함수는 가능한 한 벡터화 연산(Vectorized Operation)을 사용해야 한다. 원소별 산술 연산(Element-Wise Arithmetic), 조건부 선택(Conditional Selection), 브로드캐스팅(Broadcasting) 및 축소 연산(Reduction Operation)을 사용하면 전체 학습 배치를 효율적으로 처리할 수 있다. 구현 과정에서는 배열 차원(Array Dimension), 수치 데이터 유형(Numerical Data Type) 및 역방향 계산에 필요한 중간값(Intermediate Value)을 신중하게 관리해야 한다.

수치적 안정성(Numerical Stability)은 전체 설계 과정에서 평가되어야 한다. 로그(Logarithm), 지수 연산(Exponential Operation), 나눗셈(Division) 또는 높은 거듭제곱(Large Power)을 포함하는 사용자 정의 목적 함수는 오버플로(Overflow), 언더플로(Underflow) 또는 정의되지 않은 수치적 결과(Undefined Numerical Result)를 생성할 수 있다. 안정적인 수학적 재구성(Stable Mathematical Reformulation), 적절한 입력 검증(Input Validation) 및 신중하게 선택된 수치적 보호 장치(Numerical Safeguard)는 순방향 연산과 역방향 연산 사이의 의도된 관계를 유지하면서 이러한 위험을 감소시킬 수 있다.

기울기 검사(Gradient Checking)는 수동으로 구현된 신경망 프레임워크(Manually Implemented Neural Network Framework)에 사용자 정의 목적 함수를 도입할 때 특히 중요하다. 해석적 기울기(Analytical Gradient)는 입력값에 작은 섭동(Input Perturbation)을 적용하여 얻은 수치적 근사값(Numerical Approximation)과 비교할 수 있다. 테스트는 대표 입력값(Representative Input), 경계 조건(Boundary Condition) 및 서로 다른 축소 전략을 검토해야 하며, 미분 불가능한 지점(Non-Differentiable Point)은 선택된 부분기울기 규칙(Subgradient Convention)에 따라 처리해야 한다.

단위 테스트(Unit Testing)는 사용자 정의 손실값과 기울기가 독립적으로 계산된 수학적 결과와 일치하는지를 검증해야 한다. 추가적인 테스트는 유효하지 않은 입력값(Invalid Input), 호환되지 않는 형상(Incompatible Shape), 극단적인 수치값(Extreme Numerical Value), 가중치가 0인 관측값(Zero-Weight Observation) 및 특수한 매개변수 구성(Special Parameter Configuration)을 포함해야 한다. 복합 목적 함수 역시 개별적으로 테스트하여 각각의 구성 요소가 전체 손실(Total Loss)과 누적 기울기(Accumulated Gradient)에 올바르게 기여하는지를 확인해야 한다.

사용자 정의 손실 함수의 효과성(Effectiveness)은 궁극적으로 통제된 학습 실험(Controlled Training Experiment)을 통해 평가되어야 한다. 사용자 정의 목적 함수를 표준 기준 모델(Standard Baseline)과 비교하면 추가적인 복잡성(Additional Complexity)이 의미 있는 개선을 제공하는지를 판단하는 데 도움이 된다. 수치적인 학습 손실(Training Loss)에만 의존하는 대신 검증 지표(Validation Metric), 수렴 동작(Convergence Behavior), 기울기 분포(Gradient Distribution) 및 응용 분야별 오차 특성(Application-Specific Error Characteristic)을 함께 분석해야 한다.

완전한 처음부터 구현하는 신경망 프레임워크(Complete From-Scratch Neural Network Framework)에서 사용자 정의 손실 함수는 시스템 아키텍처(Architecture)의 근본적인 변경 없이 학습 역량(Learning Capability)을 확장한다. 명확한 수학적 정의(Mathematical Definition), 일관된 인터페이스, 정확한 기울기 유도(Gradient Derivation), 안정적인 수치 연산(Numerical Operation) 및 체계적인 검증(Systematic Validation)은 특수 목적 함수(Specialized Objective)의 개발과 이후 최적화 알고리즘과의 통합을 위한 신뢰할 수 있는 기반을 형성한다.

제공된 장 구성(Chapter Structure)은 사용자 정의 손실 함수를 구현 중심 주제(Implementation-Oriented Topic)로 정의하고 있지만, 구체적인 수학적 예시(Mathematical Example)를 지정하지는 않는다. 따라서 가중 회귀(Weighted Regression), 비대칭 페널티(Asymmetric Penalty), 후버 손실 함수(Huber Loss), 초점 손실 함수(Focal Loss) 및 복합 목적 함수(Composite Objective)를 앞서 설명한 손실 함수 개념의 대표적인 확장 사례(Representative Extension)로 선정하였다.

## 04.05 SGD Optimizer [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

확률적 경사 하강법(Stochastic Gradient Descent, SGD)은 신경망(Neural Network)의 학습 가능한 매개변수(Trainable Parameter)를 갱신하기 위해 사용되는 기본적인 최적화 알고리즘(Optimization Algorithm)이다. 주요 목적은 가중치(Weight)와 편향(Bias)을 기울기(Gradient)의 반대 방향으로 점진적으로 조정하여 손실 함수(Loss Function)를 최소화하는 것이다. 비교적 단순한 수학적 공식(Mathematical Formulation)에도 불구하고 확률적 경사 하강법은 다양한 고급 최적화 알고리즘(Advanced Optimization Algorithm)의 개념적 및 계산적 기반을 형성한다.

신경망을 처음부터 구현(From Scratch)할 때 최적화 알고리즘(Optimizer)은 매개변수 갱신(Parameter Update)을 담당하는 독립적인 구성 요소(Independent Component)로 동작한다. 순전파(Forward Pass)는 예측값을 생성하고, 손실 함수는 예측 오차(Prediction Error)를 측정하며, 역전파(Backward Pass)는 매개변수 기울기(Parameter Gradient)를 계산한다. 이후 확률적 경사 하강법은 이러한 기울기를 사용하여 신경망 매개변수를 수정하며, 기울기 계산(Gradient Computation)에 직접 참여하지 않고도 학습 과정의 한 번의 반복(Iteration)을 완료한다.

확률적 경사 하강법의 이론적 기반(Theoretical Foundation)은 더 낮은 목적 함수값(Objective Function Value)과 관련된 매개변수 값을 탐색하는 반복적 최적화 방법(Iterative Optimization Method)인 경사 하강법(Gradient Descent)에서 비롯된다. 기울기는 목적 함수가 국소적으로 가장 가파르게 증가하는 방향(Direction of Steepest Local Increase)을 나타낸다. 갱신 크기(Update Magnitude)가 적절하게 제어되는 경우 기울기의 반대 방향으로 이동하면 국소적인 하강 방향(Local Descent Direction)을 확보할 수 있다.

확률적 경사 하강법의 수학적 갱신 규칙(Mathematical Update Rule)은 θₜ₊₁ = θₜ − ηgₜ로 표현할 수 있다. 여기서 θₜ는 반복 단계 t에서의 매개변수 값을 나타내고, η는 학습률(Learning Rate)을 나타내며, gₜ는 선택된 학습 샘플(Training Sample) 또는 미니배치(Mini-Batch)로부터 추정된 기울기를 나타낸다. 이러한 갱신 규칙은 각각의 학습 가능한 매개변수에 독립적으로 적용되면서 신경망의 전체적인 동작을 종합적으로 변화시킨다.

기존의 배치 경사 하강법(Batch Gradient Descent)은 각각의 매개변수 갱신을 수행하기 전에 전체 학습 데이터셋(Training Dataset)을 사용하여 기울기를 계산한다. 이러한 접근 방식은 경험적 학습 목적 함수(Empirical Training Objective)에 대한 정확한 기울기를 제공하지만, 데이터셋의 크기가 증가함에 따라 계산 요구량(Computational Requirement)도 증가한다. 대규모 데이터셋을 사용하여 대규모 신경망(Large-Scale Neural Network)을 학습할 때 모델을 갱신하기 전에 모든 관측값을 처리하는 방식은 비효율적일 수 있다.

확률적 경사 하강법은 데이터셋에서 선택된 개별 학습 샘플(Individual Training Sample)을 사용하여 기울기를 추정함으로써 이러한 한계를 해결한다. 각각의 샘플은 전체 최적화 방향(Overall Optimization Direction)에 대한 근사적 표현(Approximate Representation)을 제공한다. 개별 기울기 추정값(Gradient Estimate)은 상당한 변동성(Variability)을 포함할 수 있지만, 반복적인 갱신(Repeated Update)을 통해 매개변수를 학습 목적 함수값이 더 낮은 영역으로 점진적으로 유도할 수 있다.

미니배치 확률적 경사 하강법(Mini-Batch Stochastic Gradient Descent)은 전체 배치 최적화(Full-Batch Optimization)와 단일 샘플 최적화(Single-Sample Optimization) 사이의 실용적인 절충안(Practical Compromise)을 제공한다. 하나의 관측값이나 전체 데이터셋을 처리하는 대신 상대적으로 작은 학습 샘플 그룹을 사용하여 기울기를 계산한다. 이러한 접근 방식은 벡터화 연산(Vectorized Operation)을 통해 계산 효율성(Computational Efficiency)을 향상시키는 동시에 개별 관측값과 관련된 기울기 변동성(Gradient Variability)을 감소시킨다.

미니배치에서 추정된 기울기는 일반적으로 개별 샘플 기울기(Individual Sample Gradient)의 평균으로 계산된다. 샘플이 균등하게 선택되는 경우 이러한 추정값은 전체 학습 기울기(Full Training Gradient)에 대한 불편 추정값(Unbiased Estimate)을 제공할 수 있다. 그러나 추정값의 정확성은 배치 구성(Batch Composition), 샘플링 전략(Sampling Strategy) 및 학습 데이터셋의 통계적 특성(Statistical Characteristic)에 따라 달라진다.

학습률(Learning Rate)은 기본적인 확률적 경사 하강법에서 가장 중요한 설정 가능한 하이퍼파라미터(Configurable Hyperparameter)이다. 학습률은 계산된 기울기에 대응하여 매개변수가 얼마나 멀리 이동하는지를 결정한다. 지나치게 큰 학습률은 최적화 과정(Optimization Process)이 바람직한 매개변수 영역을 지나치거나 불안정해지도록 만들 수 있다. 반면 지나치게 작은 학습률은 느린 수렴(Slow Convergence)을 유발하고 훨씬 더 많은 학습 반복(Training Iteration)을 요구할 수 있다.

학습률과 기울기 크기(Gradient Magnitude) 사이의 관계는 각각의 매개변수 갱신에 대한 실제 크기를 결정한다. 기울기가 극단적으로 큰 경우 작은 학습률이 반드시 안정적인 최적화(Stable Optimization)를 보장하는 것은 아니다. 마찬가지로 기울기가 작은 경우 상대적으로 큰 학습률을 사용하더라도 매개변수 변화량(Parameter Change)은 매우 작을 수 있다. 이러한 두 가지 수치를 함께 모니터링하면 최적화 동작(Optimization Behavior)을 더욱 의미 있게 이해할 수 있다.

NumPy 기반 신경망 프레임워크(NumPy-Based Neural Network Framework)에서 확률적 경사 하강법은 일관된 최적화 인터페이스(Optimizer Interface)를 통해 동작해야 한다. 최적화 알고리즘은 수치값과 대응하는 기울기를 포함하는 학습 가능한 매개변수 객체(Trainable Parameter Object)에 대한 참조(Reference)를 입력받는다. 전용 갱신 메서드(Step Method)는 매개변수 갱신 연산을 수행하며, 동일한 최적화 구현을 선형 계층(Linear Layer), 정규화 계층(Normalization Layer) 및 학습 가능한 매개변수를 포함하는 기타 구성 요소에서 사용할 수 있도록 한다.

매개변수 컨테이너(Parameter Container)는 최적화 로직(Optimization Logic)을 신경망 아키텍처(Neural Network Architecture)로부터 분리하기 위한 중요한 추상화(Abstraction)를 제공한다. 각각의 컨테이너는 매개변수 값, 누적 기울기(Accumulated Gradient) 및 해당 매개변수의 학습 가능 여부를 나타내는 정보를 유지해야 한다. 확률적 경사 하강법은 개별 신경망 계층에서 수행되는 수학적 연산에 대한 지식 없이도 등록된 매개변수 컨테이너를 순회(Iteration)할 수 있다.

매개변수 갱신은 일반적으로 최적화 알고리즘과 신경망 사이에서 공유되는 참조를 유지하기 위해 제자리 연산(In-Place Operation)으로 수행되어야 한다. 매개변수 배열(Parameter Array)을 관련 없는 새로운 객체로 대체하면 다른 프레임워크 구성 요소에서 유지하는 참조가 무효화될 수 있다. 학습률로 조정된 기울기(Learning-Rate-Scaled Gradient)를 제자리 뺄셈(In-Place Subtraction)으로 적용하면 이후의 순방향 계산(Forward Computation)에서 새롭게 갱신된 매개변수 값을 사용하도록 보장할 수 있다.

기울기 초기화(Gradient Initialization)와 기울기 초기화 처리(Gradient Clearing)는 전체 학습 과정에서 일관되게 관리되어야 한다. 많은 신경망 프레임워크는 역전파(Backpropagation) 과정에서 기울기를 누적하므로 이전에 계산된 기울기가 매개변수 컨테이너에 남아 있을 수 있다. 기울기 초기화 메서드(Zero-Gradient Method)는 새로운 독립적인 학습 반복을 시작하기 전에 이러한 값을 0으로 재설정하여 서로 관련 없는 미니배치 사이에서 의도하지 않은 기울기 누적(Unintended Gradient Accumulation)이 발생하는 것을 방지해야 한다.

의도적인 기울기 누적(Intentional Gradient Accumulation)은 이러한 초기화 규칙에 대한 예외를 제공한다. 사용 가능한 메모리(Memory)가 물리적 배치 크기(Physical Batch Size)를 제한하는 경우 하나의 최적화 단계(Optimizer Step)를 수행하기 전에 여러 개의 작은 미니배치로부터 계산된 기울기를 누적할 수 있다. 누적된 기울기는 의도된 유효 배치 목적 함수(Effective Batch Objective)를 재현할 수 있도록 적절하게 정규화되어야 하며, 특히 각 미니배치에 포함된 샘플의 개수가 서로 다른 경우 이러한 정규화가 중요하다.

최적화 알고리즘은 필요한 모든 역방향 계산(Backward Computation)이 완료된 이후에만 매개변수 갱신을 적용해야 한다. 기울기가 아직 전파되고 있는 동안 가중치를 갱신하면 이전 계층(Preceding Layer)이 순전파 과정에서 사용된 값과 다른 매개변수 값을 사용하게 될 수 있다. 역전파와 매개변수 갱신 사이의 명확한 분리(Clear Separation)를 유지하면 각각의 학습 반복 내에서 수학적 일관성(Mathematical Consistency)을 보존할 수 있다.

공유 매개변수(Shared Parameter)는 확률적 경사 하강법을 구현할 때 추가적인 고려사항을 요구한다. 하나의 매개변수 객체가 여러 계산 경로(Computational Path)에 참여할 수 있으며, 이로 인해 여러 기울기 기여도(Gradient Contribution)가 생성될 수 있다. 이러한 기여도는 최적화 이전에 누적되어야 하며, 공유 매개변수는 각각의 최적화 단계에서 한 번만 갱신되어야 한다. 중복 매개변수 등록(Duplicate Parameter Registration)은 의도하지 않은 반복 갱신(Repeated Update)을 발생시킬 수 있다.

가중치 감쇠(Weight Decay)는 지나치게 큰 매개변수 값을 억제하기 위해 기본적인 확률적 경사 하강법에 통합할 수 있다. L2 정규화(L2 Regularization)가 매개변수 제곱의 합에 λ/2를 곱한 값으로 정의되는 경우, 결과적인 갱신 규칙은 θₜ₊₁ = θₜ − η(gₜ + λθₜ)가 된다. 모멘텀(Momentum)을 사용하지 않는 일반적인 확률적 경사 하강법에서 이러한 공식은 매개변수 갱신 과정에서 대응하는 곱셈형 가중치 감쇠(Multiplicative Weight Decay)를 적용하는 것과 수학적으로 동일하다.

서로 다른 매개변수 그룹(Parameter Group)은 서로 다른 최적화 설정(Optimization Configuration)을 요구할 수 있다. 예를 들어, 사전 학습된 계층(Pretrained Layer)은 새롭게 초기화된 출력 계층(Newly Initialized Output Layer)보다 작은 학습률을 사용하는 것이 유리할 수 있으며, 편향과 정규화 매개변수(Normalization Parameter)는 가중치 감쇠 적용 대상에서 제외될 수 있다. 매개변수 그룹을 지원하면 최소한의 확률적 경사 하강법 구현에서도 아키텍처 특화 최적화 로직(Architecture-Specific Optimization Logic)을 도입하지 않고 이러한 요구사항을 수용할 수 있다.

지나치게 큰 기울기가 학습 안정성(Training Stability)을 위협하는 경우 확률적 경사 하강법의 갱신 이전에 기울기 클리핑(Gradient Clipping)을 적용할 수 있다. 값 클리핑(Value Clipping)은 개별 기울기 원소(Gradient Element)를 사전 정의된 구간(Predefined Interval)으로 제한하며, 노름 클리핑(Norm Clipping)은 결합된 기울기 크기가 지정된 임계값(Threshold)을 초과하는 경우 기울기의 크기를 재조정한다. 이러한 기법은 실질적인 갱신 방향(Update Direction) 또는 갱신 크기를 변경하므로 학습 프레임워크 내에서 명시적으로 설정되어야 한다.

확률적 경사 하강법은 비교적 단순한 산술 연산(Arithmetic Operation)을 필요로 하지만, 수치적 안정성(Numerical Stability)은 여전히 중요하다. 비수치 값(Not a Number, NaN)이나 무한대(Infinity)를 포함하는 유효하지 않은 기울기(Invalid Gradient)는 학습 가능한 매개변수를 즉시 손상시키고 이후의 계산에 영향을 미칠 수 있다. 강건한 구현(Robust Implementation)은 저장된 매개변수 값을 수정하기 전에 기울기 값을 검증하고, 호환되지 않는 배열 형상(Incompatible Array Shape)을 감지하며, 비정상적인 갱신 크기(Abnormal Update Magnitude)를 보고할 수 있다.

확률적 경사 하강법의 확률적 특성(Stochastic Nature)은 학습 손실(Training Loss)에서 특징적인 변동(Fluctuation)을 발생시킨다. 개별 미니배치는 전체 데이터셋을 기준으로 측정된 손실을 일시적으로 증가시키는 기울기를 생성할 수 있다. 이러한 변동이 반드시 구현 오류(Implementation Error)를 나타내는 것은 아니다. 여러 학습 반복 또는 에포크(Epoch)에 걸친 평균 손실(Average Loss)을 모니터링하면 전체적인 최적화 궤적(Optimization Trajectory)을 더욱 신뢰성 있게 파악할 수 있다.

배치 크기(Batch Size)는 확률적 경사 하강법의 계산 성능(Computational Performance)과 통계적 동작(Statistical Behavior)에 모두 영향을 미친다. 일반적으로 작은 배치는 더 많은 잡음(Noise)을 포함하는 기울기 추정값을 생성하는 반면, 큰 배치는 전체 학습 기울기에 대한 더욱 일관된 근사값(Consistent Approximation)을 제공한다. 따라서 배치 크기를 변경하는 경우 유사한 학습 동작(Learning Behavior)을 유지하기 위해 학습률, 학습 기간(Training Duration) 및 기타 최적화 설정을 조정해야 할 수 있다.

모멘텀 기반 최적화 알고리즘(Momentum-Based Optimization Algorithm)이나 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)과 달리 기본적인 확률적 경사 하강법은 각각의 매개변수에 대한 과거 기울기 통계(Historical Gradient Statistics)를 유지하지 않는다. 이러한 특성은 추가적인 메모리 요구량(Memory Requirement)을 감소시키고, 구현(Implementation), 디버깅(Debugging) 및 체크포인트 관리(Checkpoint Management)를 단순화한다. 최적화 알고리즘은 주로 자체 설정 정보(Configuration Information)만을 필요로 하며, 신경망 매개변수 컨테이너는 각각의 갱신에 필요한 수치값과 기울기를 유지한다.

단위 테스트(Unit Testing)는 간단한 매개변수 배열과 사전 결정된 기울기(Predetermined Gradient)를 사용하여 확률적 경사 하강법의 갱신 동작을 검증해야 한다. 예상되는 갱신값(Expected Updated Value)은 수학적 갱신 규칙으로부터 독립적으로 계산한 후 실제 구현 결과와 비교할 수 있다. 추가적인 테스트는 영 기울기(Zero Gradient), 서로 다른 학습률, 동결된 매개변수(Frozen Parameter), 공유 매개변수 및 선택적인 가중치 감쇠 설정(Optional Weight Decay Configuration)을 포함해야 한다.

간단한 이차 목적 함수(Quadratic Objective)를 사용하는 통제된 최적화 실험(Controlled Optimization Experiment)은 확률적 경사 하강법의 동작을 검증하기 위한 효과적인 방법을 제공한다. L(θ) = 0.5θ²와 같은 함수에서 기울기는 θ와 동일하므로 매개변수 궤적(Parameter Trajectory)을 직접 계산할 수 있다. 이론적 갱신값(Theoretical Update)과 관측된 갱신값(Observed Update)을 비교하면 잘못된 기울기 부호(Incorrect Gradient Sign), 학습률 스케일링 오류(Learning Rate Scaling Error) 또는 의도하지 않은 반복적인 매개변수 수정(Unintended Repeated Parameter Modification)을 식별하는 데 도움이 된다.

완전한 신경망 학습 파이프라인(Complete Neural Network Training Pipeline)에서 확률적 경사 하강법은 역전파의 수학적 결과(Mathematical Result)를 실제 매개변수 학습(Parameter Learning)과 연결한다. 모듈형 인터페이스(Modular Interface)를 통해 서로 다른 손실 함수와 신경망 아키텍처가 공통된 최적화 메커니즘(Common Optimization Mechanism)을 공유할 수 있다. 이후 학습률 스케줄링(Learning Rate Scheduling), 모멘텀 및 적응형 기울기 기법(Adaptive Gradient Technique)은 기울기 계산과 매개변수 갱신 사이의 근본적인 분리를 유지하면서 이러한 메커니즘을 확장할 수 있다.

궁극적으로 확률적 경사 하강법은 신경망 최적화(Neural Network Optimization)를 처음부터 구현하기 위한 투명하고 계산적으로 효율적인 기반을 제공한다. 갱신 규칙, 확률적 기울기 추정(Stochastic Gradient Estimation), 학습률 동작(Learning Rate Behavior), 매개변수 관리(Parameter Management) 및 검증 요구사항(Validation Requirement)을 이해하는 것은 신뢰할 수 있는 학습 시스템(Reliable Training System)을 개발하는 데 필수적이다. 이러한 원칙은 모멘텀(Momentum), 네스테로프 가속(Nesterov Acceleration), RMSProp, Adam 및 학습률 스케줄링을 구현하기 위한 기반을 형성한다.

## 04.06 Momentum and Nesterov [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

모멘텀(Momentum)과 네스테로프 가속 경사법(Nesterov Accelerated Gradient, NAG)은 이전 매개변수 갱신(Parameter Update)의 정보를 활용하여 최적화 성능을 향상시키는 확률적 경사 하강법(Stochastic Gradient Descent, SGD)의 확장 기법이다. 각각의 갱신을 현재 기울기(Current Gradient)만으로 결정하는 기본적인 확률적 경사 하강법과 달리 이러한 방법은 과거 이동 방향(Historical Direction of Movement)에 대한 정보를 유지한다. 이러한 추가적인 정보는 신경망 학습(Neural Network Training) 과정에서 수렴(Convergence)을 가속하고 바람직하지 않은 진동(Oscillation)을 감소시킬 수 있다.

모멘텀의 도입 목적은 불균일한 곡률(Uneven Curvature)을 가진 목적 함수(Objective Function)를 최적화할 때 특히 명확하게 나타난다. 이러한 환경에서는 특정 매개변수 차원(Parameter Dimension)을 따라 기울기가 빠르게 변화하는 반면, 다른 차원에서는 상대적으로 일관된 방향을 유지할 수 있다. 기본적인 경사 하강법(Gradient Descent)은 가파른 방향(Steep Direction)을 반복적으로 가로지르면서 완만한 방향(Shallow Direction)으로는 제한적인 진전을 이루어 비효율적인 최적화 궤적(Optimization Trajectory)을 형성할 수 있다.

모멘텀은 연속적인 기울기(Successive Gradient)로부터 정보를 누적하는 속도 변수(Velocity Variable)를 도입하여 이러한 문제를 해결한다. 기울기가 지속적으로 유사한 방향을 가리키는 경우 각각의 기여도(Contribution)는 누적된 속도(Accumulated Velocity)를 강화한다. 반면 기울기의 방향이 반복적으로 변화하는 경우 각각의 기여도는 부분적으로 상쇄된다. 이러한 메커니즘(Mechanism)은 생산적인 방향(Productive Direction)으로 지속적인 이동을 유도하는 동시에 진동 동작(Oscillatory Behavior)을 감소시킨다.

모멘텀의 동작은 종종 물리적 표면(Physical Surface)을 따라 이동하는 물체의 움직임과 비교된다. 경사면을 따라 아래로 이동하는 물체는 속도를 축적하는 반면, 마찰(Friction)은 이전 움직임의 영향을 점진적으로 감소시킨다. 이러한 비유(Analogy)는 알고리즘에 대한 직관적인 이해(Intuitive Understanding)를 제공하지만, 신경망 최적화에서 모멘텀은 명시적인 물리 시뮬레이션(Physical Simulation)이 아니라 수치적 점화 관계(Numerical Recurrence Relation)를 통해 구현된다.

고전적 모멘텀 갱신(Classical Momentum Update)은 vₜ₊₁ = μvₜ − ηgₜ로 표현할 수 있으며, 이후 θₜ₊₁ = θₜ + vₜ₊₁을 적용한다. 여기서 vₜ는 현재 속도(Current Velocity)를 나타내고, μ는 모멘텀 계수(Momentum Coefficient)를 나타내며, η는 학습률(Learning Rate)을 나타낸다. 또한 gₜ는 현재 매개변수 값 θₜ에서 평가된 기울기를 나타낸다. 속도 변수는 일반적으로 학습을 시작하기 전에 0으로 초기화(Initialization)된다.

모멘텀 계수는 이전 갱신(Previous Update)이 이후의 최적화 단계(Optimization Step)에 얼마나 강하게 영향을 미치는지를 결정한다. 모멘텀 계수가 0이면 알고리즘은 일반적인 확률적 경사 하강법으로 단순화된다. 더 큰 계수는 과거 이동 정보(Historical Movement Information)를 더 오랜 기간 유지하여 일관된 기울기가 더욱 강한 누적 갱신(Cumulative Update)을 생성하도록 한다. 일반적으로 0.9가 초기 설정값(Initial Configuration)으로 사용되지만, 적절한 값은 학습 문제(Learning Problem)에 따라 달라진다.

누적 속도는 이전 기울기들의 지수 가중 결합(Exponentially Weighted Combination)으로 해석할 수 있다. 최근 기울기(Recent Gradient)는 더 강하게 기여하는 반면, 오래된 기울기(Older Gradient)는 모멘텀 계수를 반복적으로 곱하는 과정에서 점진적으로 영향력을 잃는다. 이러한 시간적 가중치 부여 메커니즘(Temporal Weighting Mechanism)은 일종의 기울기 평활화(Gradient Smoothing)를 제공하며, 확률적 미니배치 샘플링(Stochastic Mini-Batch Sampling)으로 인해 발생하는 단기 변동(Short-Term Fluctuation)의 영향을 감소시킬 수 있다.

모멘텀과 학습률은 모두 매개변수 갱신 크기(Parameter Update Magnitude)에 영향을 미치므로 함께 고려해야 한다. 일정한 기울기(Constant Gradient)와 고정된 학습률(Fixed Learning Rate) 조건에서 고전적 모멘텀의 속도는 −ηg/(1 − μ)에 수렴한다. 따라서 학습률을 조정하지 않고 모멘텀 계수를 증가시키면 실질적인 갱신 크기(Effective Update Magnitude)가 상당히 증가할 수 있으며, 잠재적으로 최적화 불안정성(Optimization Instability)을 유발할 수 있다.

대안적인 모멘텀 공식(Alternative Momentum Formulation)은 학습률이 이미 포함된 속도 변수 대신 기울기 누적 변수(Gradient Accumulator)를 유지한다. 예를 들어, 누적 변수는 uₜ₊₁ = μuₜ + gₜ로 갱신할 수 있으며, 이후 θₜ₊₁ = θₜ − ηuₜ₊₁을 적용한다. 이러한 규칙은 일정한 학습률과 이에 대응하는 초기화 조건에서는 앞서 설명한 속도 기반 공식(Velocity-Based Formulation)과 동일하지만, 학습률이 변화하는 경우 두 방식의 동작은 서로 달라질 수 있다.

네스테로프 가속 경사법(Nesterov Accelerated Gradient)은 기울기를 평가하는 위치(Gradient Evaluation Position)를 변경함으로써 고전적 모멘텀을 확장한다. 현재 매개변수 위치(Current Parameter Position)에서만 기울기를 계산하는 대신, 먼저 누적된 모멘텀이 이동하고 있는 예상 위치(Anticipated Position)를 추정한다. 이후 이러한 예상 위치에서 기울기를 평가함으로써 최종 매개변수 갱신(Final Parameter Update)이 완료되기 전에 보정 신호(Corrective Signal)를 제공한다.

네스테로프 가속(Nesterov Acceleration)의 수학적 공식(Mathematical Formulation)은 선행 탐색 위치(Lookahead Position)인 θ̃ₜ = θₜ + μvₜ를 계산하는 것에서 시작한다. 해당 위치에서 기울기는 g̃ₜ = ∇L(θ̃ₜ)로 평가된다. 이후 속도는 vₜ₊₁ = μvₜ − ηg̃ₜ를 사용하여 갱신되며, 최종 매개변수 값은 θₜ₊₁ = θₜ + vₜ₊₁로 계산된다. 이러한 연산은 네스테로프 가속을 고전적 모멘텀과 구분하는 핵심적인 특성이다.

선행 탐색 메커니즘(Lookahead Mechanism)은 네스테로프 가속이 모멘텀 기반 갱신(Momentum-Driven Update)을 완전히 적용하기 전에 최적화 지형(Optimization Landscape)의 변화를 고려할 수 있도록 한다. 예상 위치가 기울기의 방향이 변화하는 영역에 접근하는 경우 보정 기울기(Corrective Gradient)는 과도한 이동(Excessive Movement)을 감소시킬 수 있다. 이러한 예측적 동작(Anticipatory Behavior)은 최적화 반응성(Optimization Responsiveness)을 향상시킬 수 있지만, 목표 지점을 지나치는 과도 이동(Overshooting)이 완전히 제거된다는 것을 보장하지는 않는다.

따라서 고전적 모멘텀과 네스테로프 가속은 주로 기울기 평가 전략(Gradient Evaluation Strategy)에서 차이를 보인다. 고전적 모멘텀은 과거 속도(Historical Velocity)와 현재 매개변수 위치에서 평가된 기울기를 결합한다. 네스테로프 가속은 과거 속도와 예상 위치에서 평가된 기울기를 결합한다. 두 방법 모두 과거 정보(Historical Information)를 유지하지만, 네스테로프 가속은 더욱 미래 지향적인 보정 메커니즘(Forward-Looking Correction Mechanism)을 도입한다.

NumPy 기반 신경망 프레임워크(NumPy-Based Neural Network Framework)에서 고전적 모멘텀은 기존 확률적 경사 하강법 최적화 알고리즘(SGD Optimizer)에 지속적인 속도 배열(Persistent Velocity Array)을 추가하여 구현할 수 있다. 각각의 학습 가능한 매개변수(Trainable Parameter)는 호환되는 차원(Dimension)과 수치 표현(Numerical Representation)을 가진 대응 속도 배열을 필요로 한다. 이러한 배열은 전체 학습 과정에서 과거 최적화 정보(Historical Optimization Information)가 보존되도록 학습 반복(Training Iteration) 사이에서도 지속적으로 유지되어야 한다.

최적화 인터페이스(Optimizer Interface)는 기본적인 확률적 경사 하강법에서 확립된 기울기 계산(Gradient Computation)과 매개변수 갱신 사이의 분리를 유지해야 한다. 역전파(Backward Pass)는 기울기를 계산하여 매개변수 컨테이너(Parameter Container)에 저장하며, 최적화 단계(Optimizer Step)는 속도 상태(Velocity State)를 갱신하고 매개변수 값을 수정한다. 이러한 모듈형 구성(Modular Organization)을 통해 개별 계층 구현(Layer Implementation)을 변경하지 않고도 모멘텀을 서로 다른 신경망 아키텍처(Neural Network Architecture)와 손실 함수(Loss Function)에 적용할 수 있다.

네스테로프 가속을 직접 구현(Direct Implementation)하려면 최적화 알고리즘과 학습 루프(Training Loop) 사이의 추가적인 조정(Coordination)이 필요하다. 순방향 계산(Forward Computation)과 역방향 계산(Backward Computation)을 수행하기 전에 매개변수가 일시적으로 선행 탐색 위치를 나타내도록 설정해야 한다. 해당 위치에서 기울기를 계산한 이후 프레임워크는 원래 매개변수 값(Original Parameter Value)과 새롭게 계산된 속도에 일관되도록 최종 갱신을 적용해야 한다.

대안적인 구현 방식(Alternative Implementation)은 각각의 순전파(Forward Pass) 이전에 매개변수를 명시적으로 이동시키지 않고도 네스테로프 보정(Nesterov Correction)을 통합하는 재매개변수화 갱신 규칙(Reparameterized Update Rule)을 사용한다. 고정된 학습률 조건에서 일반적인 공식은 uₜ₊₁ = μuₜ + gₜ를 사용하여 버퍼(Buffer)를 유지하고, θₜ₊₁ = θₜ − η(gₜ + μuₜ₊₁)을 적용한다. 이러한 공식은 일관된 상태 규칙(State Convention)하에서 선행 탐색 좌표(Lookahead Coordinate)를 기반으로 수행되는 최적화에 해당한다.

두 가지 네스테로프 공식 중 어느 하나를 구현할 때도 저장된 매개변수(Stored Parameter)와 최적화 상태(Optimizer State)의 의미를 명확하게 정의해야 한다. 서로 다른 모멘텀 규칙(Momentum Convention)에서 사용되는 수식을 혼합하면 잘못된 갱신 크기(Incorrect Update Magnitude) 또는 중복된 모멘텀 기여도(Duplicate Momentum Contribution)가 발생할 수 있다. 특히 학습률 스케줄(Learning Rate Schedule)을 도입할 때는 학습률 변화가 서로 다른 수치적 공식(Numerical Formulation) 사이의 동등성(Equivalence)을 변경할 수 있으므로 각별한 주의가 필요하다.

모멘텀은 체크포인트 관리(Checkpoint Management)에 포함되어야 하는 지속적인 최적화 상태(Persistent Optimizer State)를 도입한다. 신경망 가중치(Network Weight)만 저장하는 방식으로는 학습 과정에서 누적된 과거 속도 정보를 보존할 수 없다. 최적화를 일관되게 재개(Resume Optimization)하기 위해 프레임워크는 속도 배열, 모멘텀 계수, 학습률 및 이후의 매개변수 갱신을 재현하는 데 필요한 관련 스케줄링 상태(Scheduling State)를 저장하고 복원해야 한다.

기울기 초기화(Gradient Clearing)는 모멘텀 상태 관리(Momentum State Management)와 독립적으로 유지되어야 한다. 새로운 학습 반복을 시작하기 전에 매개변수 기울기(Parameter Gradient)를 초기화하면 미니배치 사이에서 의도하지 않은 누적(Unintended Accumulation)이 발생하는 것을 방지할 수 있다. 반면 속도 배열은 과거 값을 지속적으로 유지해야 한다. 기울기와 함께 속도 버퍼(Velocity Buffer)를 실수로 초기화하면 사실상 모멘텀 메커니즘이 제거되어 최적화 알고리즘이 일반적인 확률적 경사 하강법과 동일하게 동작하게 된다.

가중치 감쇠(Weight Decay)와 기울기 클리핑(Gradient Clipping)은 모멘텀 기반 최적화(Momentum-Based Optimization)에 통합할 수 있지만, 적용 순서(Operation Ordering)는 결과적인 갱신 동작(Update Behavior)에 영향을 미친다. 속도 누적(Velocity Accumulation) 이전에 L2 정규화(L2 Regularization)를 기울기에 포함하면 해당 기여도는 과거 모멘텀 상태(Historical Momentum State)의 일부가 된다. 분리형 가중치 감쇠(Decoupled Weight Decay)를 매개변수에 직접 적용하면 서로 다른 점화 관계(Recurrence Relation)가 형성되므로 별도의 설정(Distinct Configuration)으로 처리해야 한다.

모멘텀과 기울기 클리핑 사이의 상호작용(Interaction) 역시 신중하게 고려해야 한다. 현재 기울기를 클리핑하면 속도에 대한 즉각적인 기여도(Immediate Contribution)를 제한할 수 있지만, 전체 누적 갱신(Total Accumulated Update)을 반드시 제한하는 것은 아니다. 큰 과거 속도는 현재 기울기가 클리핑된 경우에도 상당한 매개변수 이동(Parameter Movement)을 지속적으로 발생시킬 수 있다. 속도 노름(Velocity Norm)을 모니터링하면 이러한 동작을 식별하는 데 도움이 된다.

모멘텀 기반 최적화의 계산 오버헤드(Computational Overhead)는 대규모 신경망(Large-Scale Neural Network)의 순방향 및 역방향 연산과 비교하면 상대적으로 작다. 그러나 각각의 학습 가능한 매개변수에 대해 하나의 추가적인 속도 배열을 유지하면 최적화 알고리즘의 메모리 사용량(Optimizer Memory Consumption)이 증가한다. 이러한 요구사항은 대규모 모델(Large-Scale Model), 메모리 제약 학습 시스템(Memory-Constrained Training System) 또는 여러 부동소수점 표현(Floating-Point Representation)을 지원하는 수치 계산 프레임워크(Numerical Framework)를 구현할 때 중요해진다.

단위 테스트(Unit Testing)는 사전 결정된 기울기(Predetermined Gradient)와 간단한 매개변수 배열(Parameter Array)을 사용하여 여러 번의 연속적인 반복(Consecutive Iteration)에 걸쳐 모멘텀 갱신을 검증해야 한다. 첫 번째 갱신만 테스트하는 것은 충분하지 않다. 초기 속도가 0이기 때문에 과거 상태 누적(Historical State Accumulation) 과정의 오류가 드러나지 않을 수 있기 때문이다. 추가적인 테스트는 모멘텀 계수가 0인 경우, 변화하는 기울기 방향(Changing Gradient Direction), 체크포인트 복원(Checkpoint Restoration) 및 네스테로프 보정의 일관성(Consistency)을 검토해야 한다.

이차 목적 함수(Quadratic Objective Function)를 사용하는 통제된 최적화 실험(Controlled Optimization Experiment)은 확률적 경사 하강법, 고전적 모멘텀 및 네스테로프 가속 사이의 차이를 보여줄 수 있다. 매개변수 차원에 따라 곡률이 상당히 다른 목적 함수는 진동 및 수렴 동작(Convergence Behavior)을 관찰하는 데 특히 유용하다. 매개변수 궤적(Parameter Trajectory), 손실값(Loss Value) 및 갱신 크기를 비교하면 과거 기울기 정보가 최적화에 어떠한 영향을 미치는지에 대한 실질적인 근거를 확보할 수 있다.

네스테로프 가속은 매끄러운 볼록 최적화(Smooth Convex Optimization)에서 중요한 이론적 수렴 특성(Theoretical Convergence Property)을 가지지만, 이러한 보장(Guarantee)이 임의의 확률적 및 비볼록 신경망 목적 함수(Stochastic and Nonconvex Neural Network Objective)에 직접적으로 확장되는 것은 아니다. 실제 효과성(Practical Effectiveness)은 학습률 선택(Learning Rate Selection), 모멘텀 설정(Momentum Configuration), 배치 크기(Batch Size), 초기화(Initialization) 및 모델 아키텍처(Model Architecture)에 따라 달라진다. 따라서 적절한 최적화 방법을 선택할 때는 여전히 실험적 비교(Empirical Comparison)가 필요하다.

궁극적으로 모멘텀과 네스테로프 가속은 상태를 유지하지 않는 경사 하강법(Stateless Gradient Descent)에서 지속적인 과거 정보(Persistent Historical Information)를 유지하는 최적화 알고리즘으로 전환하는 중요한 기반을 형성한다. 이러한 방법을 처음부터 구현(From Scratch)하려면 정확한 갱신 방정식(Update Equation), 일관된 속도 규칙(Velocity Convention), 신뢰할 수 있는 상태 관리(State Management) 및 체계적인 수치 검증(Systematic Numerical Validation)이 필요하다. 이러한 원칙은 이후 RMSProp, Adam 및 기타 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)을 구현하기 위한 기반을 제공한다.

## 04.07 Adam and RMSProp [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Adam과 RMSProp은 과거 기울기 통계(Historical Gradient Statistics)에 따라 매개변수 갱신(Parameter Update)을 조정함으로써 신경망 학습(Neural Network Training)을 향상시키는 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)이다. 모든 학습 가능한 매개변수(Trainable Parameter)에 공통된 학습률(Learning Rate)을 적용하는 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 달리 이러한 알고리즘은 매개변수별 스케일링 계수(Parameter-Specific Scaling Factor)를 계산한다. 이러한 적응형 메커니즘(Adaptive Mechanism)은 매개변수 차원별 기울기 크기(Gradient Magnitude)와 최적화 동작(Optimization Behavior)의 차이를 효과적으로 수용할 수 있도록 한다.

적응형 최적화(Adaptive Optimization)의 도입 목적은 신경망 매개변수가 상당히 서로 다른 기울기 특성(Gradient Characteristic)을 나타낸다는 관찰에서 비롯된다. 일부 매개변수는 지속적으로 큰 기울기를 받는 반면, 다른 매개변수는 상대적으로 작거나 드물게 발생하는 기울기를 받는다. 따라서 모든 차원에 동일한 학습률을 적용하면 비효율적인 갱신(Inefficient Update)이 발생할 수 있으며, 특히 목적 함수(Objective Function)가 불균일한 곡률(Uneven Curvature) 또는 희소 기울기 분포(Sparse Gradient Distribution)를 가지는 경우 이러한 문제가 더욱 두드러진다.

RMSProp(Root Mean Square Propagation)은 제곱 기울기의 지수 가중 이동 평균(Exponentially Weighted Moving Average of Squared Gradients)을 유지함으로써 이러한 문제를 해결한다. 이러한 누적 통계량(Accumulated Statistic)은 각각의 매개변수와 관련된 최근 기울기의 크기를 추정한다. 현재 기울기(Current Gradient)를 이러한 통계량의 제곱근(Square Root)으로 나누면 최적화 알고리즘은 각각의 매개변수 원소(Parameter Element)에 대한 유효 학습률(Effective Learning Rate)을 독립적으로 조정할 수 있다.

RMSProp의 수학적 공식(Mathematical Formulation)은 sₜ = ρsₜ₋₁ + (1 − ρ)gₜ²의 갱신 규칙에서 시작한다. 여기서 sₜ는 누적 제곱 기울기(Accumulated Squared Gradient)를 나타내고, ρ는 감쇠 계수(Decay Coefficient)를 나타내며, gₜ는 현재 기울기를 나타낸다. 이후 매개변수 갱신은 θₜ₊₁ = θₜ − ηgₜ/(√sₜ + ε)로 계산된다. 여기서 η는 학습률이며, ε는 수치적 안정성(Numerical Stability)을 향상시키기 위한 작은 양의 상수(Small Positive Constant)이다.

RMSProp의 감쇠 계수는 과거 제곱 기울기(Historical Squared Gradient)가 얼마나 빠르게 영향력을 잃는지를 결정한다. 1에 가까운 값은 여러 이전 반복(Previous Iteration)의 정보를 포함하는 느리게 변화하는 추정값(Slowly Changing Estimate)을 생성하는 반면, 더 작은 값은 최근 기울기 변동(Recent Gradient Fluctuation)에 더욱 빠르게 반응한다. 일반적인 초기 설정(Initial Configuration)에서는 구현 방식과 학습 문제(Learning Problem)에 따라 약 0.9 또는 0.99의 감쇠 계수를 사용한다.

특정 매개변수가 지속적으로 큰 기울기를 받는 경우 누적 제곱 기울기가 증가하여 이후 갱신의 상대적 크기(Relative Magnitude)가 감소한다. 반대로 작은 기울기와 관련된 매개변수는 일반적으로 갱신 크기에 대한 축소 효과(Scaling-Down Effect)가 상대적으로 작다. 이러한 메커니즘은 각각의 개별 매개변수에 대해 학습률을 수동으로 선택하지 않고도 여러 차원에 걸친 최적화 균형(Optimization Balance)을 유지하는 데 도움이 된다.

RMSProp은 전체 학습 과정에서 제곱 기울기를 누적하는 AdaGrad(Adaptive Gradient Algorithm)의 개선된 형태로 이해할 수 있다. AdaGrad의 누적 변수(Accumulator)는 지속적으로 증가하므로 유효 학습률이 결국 지나치게 작아질 수 있다. RMSProp은 누적 합산(Cumulative Summation)을 지수 감쇠(Exponential Decay)로 대체하여 오래된 기울기 정보(Outdated Gradient Information)의 영향력을 감소시키고 장기간의 학습(Extended Training) 과정에서도 적응 능력(Adaptation Capability)을 유지할 수 있도록 한다.

Adam(Adaptive Moment Estimation)은 기울기의 일차 모멘트(First Moment)와 이차 모멘트(Second Moment)에 대한 추정값을 모두 유지함으로써 적응형 최적화를 확장한다. 일차 모멘트는 모멘텀(Momentum)과 유사하게 기울기의 지수 가중 평균(Exponentially Weighted Average)을 나타내며, 이차 모멘트는 제곱 기울기의 지수 가중 평균을 나타낸다. 이러한 통계량을 결합하면 방향 평활화(Directional Smoothing)와 매개변수별 갱신 스케일링(Parameter-Specific Update Scaling)을 동시에 제공할 수 있다.

Adam의 일차 모멘트는 mₜ = β₁mₜ₋₁ + (1 − β₁)gₜ로 계산된다. 여기서 mₜ는 누적 일차 모멘트(Accumulated First Moment)를 나타내며, β₁은 과거 기울기 정보의 지속성(Persistence)을 제어한다. 이러한 연산은 단기적인 기울기 변동(Short-Term Gradient Fluctuation)에 대한 민감도(Sensitivity)를 감소시키고 목적 함수값의 감소에 반복적으로 기여하는 방향으로 일관된 이동(Consistent Movement)이 이루어지도록 유도한다.

이차 모멘트는 vₜ = β₂vₜ₋₁ + (1 − β₂)gₜ²로 계산된다. 여기서 vₜ는 누적 비중심 이차 모멘트(Accumulated Uncentered Second Moment)를 나타내며, β₂는 감쇠 동작(Decay Behavior)을 제어한다. 통계적 분산(Statistical Variance)과 달리 이러한 통계량은 평균의 제곱(Squared Mean)을 차감하지 않는다. 이는 최근 제곱 기울기 크기에 대한 추정값을 제공하며, 서로 다른 차원에 걸쳐 매개변수 갱신을 독립적으로 정규화(Normalization)하는 데 사용할 수 있다.

두 모멘트 추정값(Moment Estimate)은 일반적으로 학습을 시작하기 전에 0으로 초기화(Initialization)된다. 따라서 초기 최적화 단계(Initial Optimization Step)에서는 이러한 값들이 0에 가까운 방향으로 편향(Bias)되며, 특히 감쇠 계수가 1에 가까울수록 이러한 현상이 더욱 두드러진다. Adam은 학습 초기 단계에서 사용 가능한 과거 정보(Historical Information)의 양이 제한적이라는 점을 보완하는 명시적인 보정 계수(Explicit Correction Factor)를 통해 이러한 초기화 편향(Initialization Bias)을 해결한다.

편향 보정된 일차 모멘트(Bias-Corrected First Moment)는 m̂ₜ = mₜ/(1 − β₁ᵗ)로 계산되며, 편향 보정된 이차 모멘트(Bias-Corrected Second Moment)는 v̂ₜ = vₜ/(1 − β₂ᵗ)로 계산된다. 반복 카운터(Iteration Counter) t는 첫 번째 매개변수 갱신에서 1부터 시작한다. 이러한 편향 보정(Bias Correction)은 학습이 진행되고 초기에 0으로 설정된 모멘트 추정값의 영향력이 감소함에 따라 점진적으로 중요성이 줄어든다.

Adam의 최종 매개변수 갱신(Final Parameter Update)은 θₜ₊₁ = θₜ − ηm̂ₜ/(√v̂ₜ + ε)로 표현된다. 보정된 일차 모멘트(Corrected First Moment)는 이동 방향(Direction of Movement)을 결정하며, 보정된 이차 모멘트(Corrected Second Moment)는 이동 크기(Movement Magnitude)를 조정한다. 모멘트 배열(Moment Array)과 관련된 모든 산술 연산(Arithmetic Operation)은 원소별 연산(Element-Wise Operation)으로 수행되므로 개별 가중치(Weight)와 편향(Bias)이 서로 다른 유효 갱신 크기(Effective Update Magnitude)를 가질 수 있다.

Adam의 일반적인 초기 하이퍼파라미터 설정(Initial Hyperparameter Configuration)은 학습률 0.001, 일차 모멘트 감쇠 계수(First-Moment Decay Coefficient) 0.9, 이차 모멘트 감쇠 계수(Second-Moment Decay Coefficient) 0.999 및 엡실론 값(Epsilon Value) 10⁻⁸을 포함한다. 이러한 설정은 많은 응용 분야에서 유용한 시작점을 제공하지만 최적의 성능(Optimal Performance)을 보장하지는 않는다. 적절한 설정은 모델 아키텍처(Model Architecture), 데이터셋 특성(Dataset Characteristic) 및 학습 목적(Training Objective)에 따라 달라진다.

엡실론 상수(Epsilon Constant)는 적응형 최적화 알고리즘에서 수치적 안정성을 유지하는 데 중요한 역할을 한다. 누적 제곱 기울기가 0에 가까워지는 경우 해당 값의 제곱근으로 나누는 연산은 지나치게 큰 스케일링 계수(Scaling Factor) 또는 정의되지 않은 결과(Undefined Result)를 생성할 수 있다. 분모(Denominator)에 엡실론을 추가하면 0으로 나누는 연산(Division by Zero)을 방지할 수 있다. 엡실론을 제곱근 내부 또는 외부에 배치하는 방식은 선택된 수학적 공식과 일관성을 유지해야 한다.

NumPy 기반 신경망 프레임워크(NumPy-Based Neural Network Framework)에서 RMSProp과 Adam은 확률적 경사 하강법과 모멘텀에서 확립된 최적화 인터페이스(Optimizer Interface)를 확장할 수 있다. RMSProp은 각각의 학습 가능한 매개변수에 대해 하나의 지속적인 제곱 기울기 누적 변수(Persistent Squared-Gradient Accumulator)를 필요로 하는 반면, Adam은 별도의 일차 모멘트 배열과 이차 모멘트 배열을 필요로 한다. 또한 Adam은 연속적인 최적화 단계(Successive Optimization Step)에서 편향 보정 계수(Bias Correction Factor)를 계산하기 위한 갱신 카운터(Update Counter)를 필요로 한다.

최적화 상태 배열(Optimizer State Array)은 대응하는 매개변수 배열(Parameter Array)과 호환되는 차원(Dimension)으로 초기화되어야 한다. 벡터화된 곱셈(Vectorized Multiplication), 덧셈(Addition), 제곱(Squaring), 제곱근 계산(Square-Root Calculation) 및 나눗셈(Division)을 통해 적응형 갱신(Adaptive Update)을 효율적으로 수행할 수 있다. 큰 기울기를 제곱하면 오버플로(Overflow)가 발생할 수 있으며, 매우 작은 기울기나 엡실론 값은 저정밀도 형식(Reduced-Precision Format)에서 표현할 수 없게 될 수 있으므로 적절한 부동소수점 정밀도(Floating-Point Precision)를 유지해야 한다.

최적화 단계(Optimizer Step)는 일관된 연산 순서(Sequence of Operations)를 따라야 한다. 먼저 역전파(Backpropagation)를 통해 기울기를 획득한 이후 갱신된 모멘트 추정값을 계산하고, 필요한 경우 편향 보정을 적용한 다음 최종 매개변수 수정(Parameter Modification)을 수행한다. 기울기 초기화(Gradient Clearing)는 최적화 상태 관리(Optimizer State Management)와 독립적으로 유지되어야 한다. 각각의 반복 이후 누적 모멘트를 초기화하면 적응형 학습 메커니즘(Adaptive Learning Mechanism)이 제거되기 때문이다.

가중치 감쇠(Weight Decay)는 적응형 최적화를 구현할 때 특별한 주의가 필요하다. L2 정규화 기울기(L2 Regularization Gradient)를 Adam에 직접 추가하면 정규화 기여도(Regularization Contribution)가 두 모멘트 추정값의 일부가 된다. AdamW는 분리형 가중치 감쇠(Decoupled Weight Decay)를 통해 이러한 상호작용(Interaction)을 해결하며, 적응형 기울기 정규화(Adaptive Gradient Normalization)와 독립적으로 매개변수 축소(Parameter Shrinkage)를 적용한다. 이러한 접근 방식은 서로 다른 최적화 동작을 생성하므로 수학적으로 상호 교환 가능한 방식(Mathematically Interchangeable Method)으로 취급해서는 안 된다.

기울기 클리핑(Gradient Clipping) 역시 지나치게 큰 기울기의 영향을 감소시키기 위해 RMSProp과 Adam에 통합할 수 있다. 모멘트 추정(Moment Estimation) 이전에 클리핑을 수행하면 누적 통계량은 원래 기울기(Original Gradient)가 아닌 클리핑된 기울기(Clipped Gradient)를 반영한다. 적응형 정규화(Adaptive Normalization)는 특정 기울기 변동을 완화할 수 있지만, 유효하지 않은 수치값(Invalid Numerical Value)을 감지하거나 불안정한 신경망 동작(Unstable Network Behavior)의 원인을 조사해야 할 필요성까지 제거하지는 않는다.

체크포인트 관리(Checkpoint Management)는 적응형 최적화 알고리즘과 관련된 지속적인 상태(Persistent State)를 보존해야 한다. 누적 기울기 통계량(Accumulated Gradient Statistics)을 복원하지 않고 신경망 매개변수만 복원하면 이후의 최적화 궤적(Optimization Trajectory)이 달라진다. 따라서 완전한 체크포인트(Complete Checkpoint)는 모멘트 배열, 갱신 카운터, 학습률, 감쇠 계수, 수치적 안정성 상수(Numerical Stability Constant) 및 관련 학습률 스케줄링 상태(Learning Rate Scheduling State)를 포함해야 한다.

적응형 최적화의 추가적인 메모리 요구량(Additional Memory Requirement)은 신경망의 규모가 증가함에 따라 더욱 중요해진다. RMSProp은 각각의 학습 가능한 매개변수에 대해 약 하나의 추가 상태값(Additional State Value)을 유지하는 반면, Adam은 약 두 개의 추가 상태값을 유지한다. 기본적인 확률적 경사 하강법과 비교하면 이러한 요구사항은 학습 메모리 사용량(Training Memory Consumption)을 증가시키며, 특히 최적화 상태가 모델 매개변수보다 높은 수치 정밀도(Numerical Precision)로 저장되는 경우 이러한 영향이 더욱 커진다.

단위 테스트(Unit Testing)는 사전 결정된 기울기 시퀀스(Predetermined Gradient Sequence)와 독립적으로 계산된 참조값(Reference Value)을 사용하여 적응형 최적화 동작을 검증해야 한다. 테스트는 모멘트 초기화(Moment Initialization), 지수 감쇠, 편향 보정, 영 기울기 동작(Zero-Gradient Behavior), 매개변수 갱신 및 체크포인트 복원(Checkpoint Restoration)을 검토해야 한다. 과거 상태 누적(Historical State Accumulation) 과정의 구현 오류(Implementation Error)는 첫 번째 반복에서 명확하게 나타나지 않을 수 있으므로 여러 번의 연속적인 최적화 단계를 비교하는 것이 필수적이다.

통제된 실험(Controlled Experiment)은 동일한 모델 초기화(Model Initialization), 데이터셋 분할(Dataset Partitioning) 및 학습 조건(Training Condition)에서 확률적 경사 하강법, 모멘텀, RMSProp 및 Adam을 비교할 수 있도록 한다. 평가 과정에서는 수렴 속도(Convergence Speed), 검증 성능(Validation Performance), 수치적 안정성, 계산 오버헤드(Computational Overhead) 및 메모리 사용량(Memory Consumption)을 고려해야 한다. 학습 손실(Training Loss)이 더 빠르게 감소한다고 해서 반드시 더 우수한 일반화 성능(Generalization Performance)을 의미하는 것은 아니며, 적응형 최적화가 기존의 확률적 경사 하강법보다 항상 우수한 것도 아니다.

궁극적으로 Adam과 RMSProp은 신경망 프레임워크를 처음부터 구현(From Scratch)하는 과정에서 적응형 학습 메커니즘을 구현하기 위한 실용적인 기반(Practical Foundation)을 제공한다. 이러한 알고리즘의 수학적 점화 관계(Mathematical Recurrence Relation), 지속적인 상태 관리(Persistent State Management), 수치적 보호 장치(Numerical Safeguard) 및 매개변수별 스케일링(Parameter-Specific Scaling)은 기존 경사 하강법(Conventional Gradient Descent)의 역량을 확장한다. 이러한 개념은 또한 적응형 최적화 알고리즘을 학습률 스케줄링(Learning Rate Scheduling) 및 완전한 학습 파이프라인(Complete Training Pipeline)과 통합하기 위한 기반을 형성한다.

제공된 장 구성(Chapter Structure)은 Adam과 RMSProp을 모멘텀 기반 최적화(Momentum-Based Optimization)와 학습률 스케줄링 사이에 위치하는 구현 중심 주제(Implementation-Oriented Topic)로 정의하고 있다. 여기에서 제시된 수학적 공식, NumPy 구현 원칙(NumPy Implementation Principle), 최적화 상태 관리 및 검증 절차(Validation Procedure)는 표준 적응형 최적화 개념(Standard Adaptive Optimization Concept)을 활용하여 해당 구조를 확장한 것이다.

## 04.08 Learning Rate Scheduler [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

학습률 스케줄링(Learning Rate Scheduling)은 신경망 학습(Neural Network Training) 과정에서 최적화 과정(Optimization Process)을 제어하기 위한 기본적인 기법이다. 전체 학습 과정에서 일정한 학습률(Constant Learning Rate)을 유지하는 대신 학습률 스케줄러(Learning Rate Scheduler)는 사전 정의된 전략(Predefined Strategy) 또는 관측된 학습 동작(Observed Training Behavior)에 따라 학습률을 변경한다. 이러한 메커니즘은 최적화 알고리즘(Optimizer)이 초기 단계의 빠른 학습 진행과 후기 단계의 더욱 정밀한 매개변수 조정(Parameter Adjustment) 사이에서 균형을 유지할 수 있도록 한다.

학습률(Learning Rate)은 최적화 알고리즘(Optimization Algorithm)에 의해 생성되는 매개변수 갱신(Parameter Update)의 크기를 결정한다. 상대적으로 큰 학습률은 최적화 지형(Optimization Landscape)에서 유망한 영역(Promising Region)으로의 이동을 가속할 수 있으며, 작은 학습률은 더욱 정교한 조정(Refined Adjustment)을 지원할 수 있다. 그러나 전체 학습 과정에서 부적절한 학습률을 유지하면 불안정한 최적화(Unstable Optimization), 느린 수렴(Slow Convergence) 또는 바람직한 해(Desirable Solution) 주변에서 지속적인 진동(Persistent Fluctuation)이 발생할 수 있다.

학습률 스케줄링은 학습률을 시간 의존적 하이퍼파라미터(Time-Dependent Hyperparameter)로 처리함으로써 이러한 한계를 해결한다. 학습률은 완료된 에포크(Epoch)의 수, 최적화 알고리즘의 갱신 횟수(Optimizer Update) 또는 모니터링된 검증 결과(Validation Result)에 따라 변화할 수 있다. 전체 학습 과정에서 학습률을 적응적으로 조정하면 기반 최적화 알고리즘(Underlying Optimizer)의 수학적 갱신 규칙(Mathematical Update Rule)을 변경하지 않고도 서로 다른 최적화 전략(Optimization Strategy)을 구현할 수 있다.

처음부터 구현된 신경망 프레임워크(From-Scratch Neural Network Framework)에서 학습률 스케줄러는 최적화 알고리즘과 연결된 독립적인 구성 요소(Independent Component)로 동작해야 한다. 최적화 알고리즘은 학습 가능한 매개변수(Trainable Parameter)의 갱신을 담당하며, 스케줄러는 이후의 갱신에서 사용될 학습률을 결정한다. 이러한 역할 분리(Separation of Responsibilities)는 모듈성(Modularity)을 향상시키고 동일한 스케줄링 전략(Scheduling Strategy)을 확률적 경사 하강법(Stochastic Gradient Descent, SGD), 모멘텀(Momentum), RMSProp 및 Adam에 적용할 수 있도록 한다.

스케줄러 인터페이스(Scheduler Interface)는 현재 학습률(Current Learning Rate)이 어떻게 계산되는지, 스케줄링 상태(Scheduling State)가 언제 다음 단계로 진행되는지, 그리고 갱신된 값이 최적화 알고리즘에 어떻게 전달되는지를 정의해야 한다. 전용 단계 메서드(Step Method)는 지정된 학습 이벤트(Training Event) 이후에 학습률을 변경할 수 있다. 또한 인터페이스는 현재 학습률을 조회하고 내부 스케줄링 상태(Internal Scheduling State)를 저장하거나 복원하기 위한 메서드(Method)를 제공할 수 있다.

가장 간단한 스케줄링 전략 중 하나는 단계적 감쇠(Step Decay)이며, 이는 사전에 결정된 학습 에포크 수에 도달할 때마다 고정된 곱셈 계수(Fixed Multiplicative Factor)를 사용하여 학습률을 감소시킨다. 수학적 표현은 ηₜ = η₀γ\^⌊t/s⌋로 나타낼 수 있다. 여기서 η₀는 초기 학습률(Initial Learning Rate)을 나타내고, γ는 감쇠 계수(Decay Factor)를 나타내며, t는 현재 에포크 인덱스(Current Epoch Index)를 나타내고, s는 감쇠 간격(Decay Interval)을 나타낸다.

단계적 감쇠는 예정된 감소 지점(Scheduled Reduction Point) 사이에서 변경되지 않는 구간별 상수 학습률(Piecewise Constant Learning Rate)을 생성한다. 이러한 동작은 최적화 알고리즘이 각각의 학습 단계(Training Phase)에서 상대적으로 일관된 갱신을 유지한 후 더 작은 학습률로 전환할 수 있도록 한다. 구현은 비교적 간단하지만, 실제 학습 진행 상황(Training Progress)에 부합하는 적절한 감쇠 간격과 감소 계수(Reduction Factor)를 선택하는 것에 따라 효과성이 달라진다.

다단계 감쇠(Multi-Step Decay)는 명시적으로 선택된 마일스톤(Milestone)에서 학습률을 감소시킬 수 있도록 기존의 단계적 감쇠 전략을 확장한다. 일정한 간격으로 학습률을 감소시키는 대신 스케줄러는 학습률 감소가 발생하는 에포크 또는 반복 인덱스(Iteration Index)의 집합을 유지한다. 이러한 접근 방식은 서로 다른 학습 단계에서 상이한 최적화 기간(Optimization Duration)이 필요한 경우 더욱 높은 유연성(Flexibility)을 제공한다.

지수 감쇠(Exponential Decay)는 단계 기반 스케줄링(Step-Based Scheduling)에 대한 더욱 부드러운 대안을 제공한다. 학습률은 ηₜ = η₀γᵗ로 계산되며, 여기서 γ는 1보다 작은 양의 감쇠 계수(Positive Decay Factor)를 나타낸다. 단계적 감쇠와 달리 지수 감쇠는 각각의 스케줄링 단계(Scheduling Step)에서 학습률을 감소시킨다. 결과적인 학습률 궤적(Learning Rate Trajectory)은 수학적 표현에서 연속적으로 변화하며, 스케줄링 인덱스(Scheduling Index)가 증가함에 따라 점진적으로 0에 접근한다.

다항식 감쇠(Polynomial Decay)는 현재 학습 진행 상황과 전체 예정 학습 기간(Total Scheduled Training Duration) 사이의 다항식 관계(Polynomial Relationship)에 따라 학습률을 변경한다. 일반적인 공식은 ηₜ = η_min + (η₀ − η_min)(1 − t/T)ᵖ로 표현된다. 여기서 T는 전체 스케줄링 단계 수(Total Number of Scheduling Steps)를 나타내고, p는 다항식 지수(Polynomial Power)를 나타내며, η_min은 최소 학습률(Minimum Learning Rate)을 나타낸다. 진행 비율(Progress Ratio)은 0과 1 사이의 범위로 제한되어야 한다.

코사인 어닐링(Cosine Annealing)은 코사인 함수(Cosine Function)에 따라 학습률을 점진적으로 감소시키는 널리 사용되는 또 다른 스케줄링 전략이다. 수학적 공식(Mathematical Formulation)은 ηₜ = η_min + 0.5(η_max − η_min)(1 + cos(πt/T))로 표현할 수 있다. 여기서 η_max와 η_min은 학습률 경계(Learning Rate Boundary)를 정의하며, T는 어닐링 기간(Annealing Period)의 길이를 나타낸다.

코사인 어닐링 스케줄(Cosine Annealing Schedule)은 스케줄링 기간의 시작과 종료 지점 부근에서 상대적으로 완만한 학습률 변화를 생성하며, 중간 단계(Intermediate Stage)에서는 더욱 큰 감소를 발생시킨다. 이러한 부드러운 전환(Smooth Transition)은 매개변수 갱신 크기(Parameter Update Magnitude)의 급격한 변화를 방지하는 데 도움이 된다. 기존의 지수 감쇠와 달리 코사인 어닐링은 설정된 기간이 종료되는 시점에 사전 정의된 최소 학습률에 도달한다.

학습률 워밍업(Learning Rate Warmup)은 학습 초기 단계에서 학습률을 점진적으로 증가시키는 기법이다. 신경망 활성화값(Network Activation), 기울기(Gradient) 및 최적화 통계량(Optimizer Statistics)이 아직 상대적으로 일관된 동작 조건(Operating Condition)에 도달하지 않은 상태에서 큰 학습률로 즉시 학습을 시작하면 불안정한 매개변수 갱신이 발생할 수 있다. 워밍업은 작은 초기 학습률에서 의도된 목표 학습률(Target Learning Rate)로 제어된 전환(Controlled Transition)을 제공한다.

선형 워밍업(Linear Warmup)은 ηₜ = η_start + (η_target − η_start)t/W로 표현할 수 있다. 여기서 W는 워밍업 단계 수(Number of Warmup Steps)를 나타내며, t는 0부터 W까지의 범위를 가진다. 워밍업 기간(Warmup Period)이 종료되면 스케줄러는 코사인 어닐링 또는 지수 감쇠와 같은 다른 스케줄링 전략으로 전환한다. 이러한 전환은 두 스케줄링 단계(Scheduling Phase) 사이에서 의도된 학습률 연속성(Learning Rate Continuity)을 유지해야 한다.

순환형 학습률 스케줄링(Cyclical Learning Rate Scheduling)은 사전에 정의된 하한 경계(Lower Boundary)와 상한 경계(Upper Boundary) 사이에서 학습률을 주기적으로 변화시킨다. 학습률을 지속적으로 감소시키는 대신 이러한 전략은 상대적으로 적극적인 최적화 단계(Aggressive Optimization Phase)와 보수적인 최적화 단계(Conservative Optimization Phase)를 교대로 적용한다. 더 큰 학습률은 서로 다른 매개변수 영역(Parameter Region)의 탐색(Exploration)을 유도할 수 있으며, 더 작은 학습률은 최적화 알고리즘이 더욱 국소적인 조정(Localized Adjustment)을 수행할 수 있도록 한다.

웜 리스타트를 적용한 코사인 어닐링(Cosine Annealing with Warm Restarts)은 하나의 어닐링 주기(Annealing Cycle)가 완료된 이후 학습률을 주기적으로 증가시킴으로써 코사인 스케줄링(Cosine Scheduling)을 확장한다. 각각의 재시작(Restart)은 잠재적으로 서로 다른 기간을 가진 새로운 스케줄링 주기를 시작한다. 학습률 스케줄링과 최적화 상태 관리(Optimizer State Management)는 서로 독립적인 역할을 수행하므로 재시작 과정에서 최적화 알고리즘의 누적 모멘텀(Accumulated Momentum)이나 적응형 통계량(Adaptive Statistics)을 반드시 초기화할 필요는 없다.

원 사이클 학습률 정책(One-Cycle Learning Rate Policy)은 전체 학습 기간에 걸쳐 초기 학습률 증가와 이후의 학습률 감소를 결합한다. 학습률은 일반적으로 사전 정의된 최댓값(Maximum Value)에 도달한 후 작은 최종값(Final Value)을 향해 점진적으로 감소한다. 일부 구현에서는 모멘텀을 학습률과 반대 방향으로 변화시키기도 하며, 이를 통해 스케줄링 구성 요소(Scheduling Component) 사이의 신중한 동기화(Synchronization)가 필요한 조정된 최적화 전략(Coordinated Optimization Strategy)을 구성한다.

지표 기반 스케줄링(Metric-Driven Scheduling)은 학습 진행 상황에만 의존하는 전략에 대한 대안을 제공한다. 정체 시 학습률 감소 스케줄링(Reduce-on-Plateau Scheduling)은 선택된 성능 지표(Performance Metric)를 모니터링하고, 사전에 정의된 평가 횟수(Evaluation Event) 동안 의미 있는 개선(Meaningful Improvement)이 발생하지 않으면 학습률을 감소시킨다. 이러한 접근 방식은 스케줄링 동작이 관측된 학습 성능(Training Performance) 또는 검증 성능(Validation Performance)에 직접적으로 반응할 수 있도록 한다.

정체 시 학습률 감소 스케줄러(Reduce-on-Plateau Scheduler)는 일반적으로 관측된 최적 지표값(Best Observed Metric Value), 인내 카운터(Patience Counter), 감소 계수 및 최소 학습률을 유지한다. 추가적인 설정에는 개선 임계값(Improvement Threshold)과 냉각 기간(Cooldown Period)이 포함될 수 있다. 구현 과정에서는 검증 손실(Validation Loss)과 같이 최소화해야 하는 지표와 분류 정확도(Classification Accuracy)와 같이 최대화해야 하는 지표를 명확하게 구분해야 한다.

스케줄링 빈도(Scheduling Frequency)는 학습 프레임워크(Training Framework) 내에서 명시적으로 정의되어야 한다. 일부 스케줄러는 에포크마다 한 번씩 동작하는 반면, 다른 스케줄러는 성공적으로 수행된 각각의 최적화 갱신 이후에 다음 단계로 진행한다. 에포크 기반 스케줄링(Epoch-Based Scheduling)과 반복 기반 스케줄링(Iteration-Based Scheduling)을 혼동하면 학습률이 의도한 것보다 훨씬 빠르거나 느리게 감소할 수 있다. 따라서 재현 가능한 최적화 동작(Reproducible Optimization Behavior)을 위해 스케줄링 단위(Scheduling Unit)를 일관되게 정의하는 것이 필수적이다.

기울기 누적(Gradient Accumulation)은 반복 기반 스케줄러(Iteration-Based Scheduler)를 사용할 때 추가적인 고려사항을 발생시킨다. 하나의 매개변수 갱신이 수행되기 전에 여러 미니배치(Mini-Batch)가 기울기 누적에 기여할 수 있다. 이러한 상황에서 최적화 갱신 횟수를 기준으로 정의된 스케줄러는 실제 매개변수 갱신이 발생할 때만 다음 단계로 진행해야 한다. 각각의 미니배치 이후에 스케줄러를 진행시키면 의도된 스케줄링 기간이 잘못 단축될 수 있다.

학습률 스케줄링과 최적화 상태(Optimizer State) 사이의 상호작용(Interaction) 역시 고려해야 한다. 모멘텀 기반 최적화(Momentum-Based Optimization)에서는 서로 다른 속도 규칙(Velocity Convention)이 변화하는 학습률에 대해 서로 다르게 반응할 수 있다. Adam과 RMSProp에서 학습률은 누적 기울기 통계량(Accumulated Gradient Statistics)을 직접 초기화하지 않고 적응적으로 정규화된 갱신(Adaptively Normalized Update)의 크기를 조정한다. 스케줄러 구현은 이러한 최적화 알고리즘별 수학적 관계(Optimizer-Specific Mathematical Relationship)를 유지해야 한다.

매개변수 그룹(Parameter Group)은 신경망의 서로 다른 구성 요소가 상이한 학습률로 동작할 수 있도록 한다. 스케줄러는 각각의 그룹에 대한 초기 학습률에 공통 곱셈 계수(Common Multiplicative Factor)를 적용함으로써 그룹 사이의 상대적인 학습률 관계(Relative Learning Rate Relationship)를 유지할 수 있다. 또는 특정 계층(Layer)이 특수한 최적화 동작(Specialized Optimization Behavior)을 요구하는 경우 서로 다른 그룹에 독립적인 스케줄링 정책(Independent Scheduling Policy)을 할당할 수도 있다.

체크포인트 관리(Checkpoint Management)는 일관된 학습 재개(Consistent Training Resumption)를 보장하기 위해 최적화 상태와 스케줄러 상태(Scheduler State)를 모두 보존해야 한다. 스케줄링 전략에 따라 저장되는 정보에는 현재 스케줄링 인덱스, 초기 학습률, 주기 경계(Cycle Boundary), 모니터링된 최적 지표값(Best Monitored Metric), 인내 카운터 및 냉각 상태(Cooldown Status)가 포함될 수 있다. 현재 학습률만 복원하는 것은 이후의 스케줄링 결정(Scheduling Decision)을 재현하기에 충분하지 않을 수 있다.

단위 테스트(Unit Testing)는 초기화(Initialization), 예정된 전환 지점(Scheduled Transition Point), 워밍업 경계(Warmup Boundary), 최소 학습률 및 학습 종료 시점(End of Training)에서 스케줄러의 동작을 검증해야 한다. 예상 학습률 값(Expected Learning Rate Value)은 독립적으로 계산한 후 실제 구현 결과(Implementation Result)와 비교할 수 있다. 추가적인 테스트는 체크포인트에서 학습을 재개하거나 여러 매개변수 그룹이 설정된 경우에도 올바른 동작(Correct Behavior)이 이루어지는지를 확인해야 한다.

학습률 모니터링(Learning Rate Monitoring)은 최적화 문제(Optimization Problem)를 진단하기 위한 중요한 정보를 제공한다. 학습 손실(Training Loss), 검증 지표(Validation Metric), 기울기 노름(Gradient Norm) 및 매개변수 갱신 크기와 함께 학습률을 기록하면 스케줄링 결정과 모델 동작(Model Behavior) 사이의 관계를 식별하는 데 도움이 된다. 예상하지 못한 손실 변동(Unexpected Loss Fluctuation)이나 조기 수렴(Premature Convergence)은 신경망 아키텍처(Neural Network Architecture)의 오류가 아니라 잘못된 스케줄링 설정(Scheduling Configuration)에서 비롯될 수 있다.

통제된 실험(Controlled Experiment)은 일관된 초기화, 데이터셋 분할(Dataset Partitioning), 최적화 알고리즘 설정(Optimizer Configuration) 및 학습 예산(Training Budget)하에서 서로 다른 스케줄링 전략을 비교해야 한다. 더욱 빠른 초기 수렴(Initial Convergence)을 생성하는 스케줄러가 반드시 더 우수한 최종 검증 성능(Final Validation Performance)을 달성하는 것은 아니다. 최적화 효율성(Optimization Efficiency)과 일반화 동작(Generalization Behavior)을 함께 평가하면 적절한 학습률 정책(Learning Rate Policy)을 선택하기 위한 더욱 신뢰할 수 있는 기반을 확보할 수 있다.

궁극적으로 학습률 스케줄링은 처음부터 구현된 신경망 프레임워크의 모듈형 최적화 아키텍처(Modular Optimization Architecture)를 완성한다. 스케줄링 로직(Scheduling Logic)을 기울기 계산(Gradient Computation) 및 매개변수 갱신과 분리함으로써 프레임워크는 유연하고 재현 가능하며 설정 가능한 학습 전략(Configurable Training Strategy)을 지원할 수 있다. 이러한 원칙은 손실 함수(Loss Function), 최적화 알고리즘, 스케줄러 및 검증 메커니즘(Validation Mechanism)을 완전한 학습 루프(Complete Training Loop)로 통합하기 위한 기반을 형성한다.

제공된 장 구성(Chapter Structure)은 학습률 스케줄링을 손실 및 최적화 장(Loss and Optimization Chapter)의 마지막 구현 중심 주제(Implementation-Oriented Topic)로 정의하고 있으며, 학습 루프 장(Training Loop Chapter)의 바로 앞에 배치하고 있다. 여기에서 제시된 스케줄링 전략, 수학적 공식, 상태 관리 원칙(State Management Principle) 및 검증 절차(Validation Procedure)는 표준 신경망 최적화 개념(Standard Neural Network Optimization Concept)을 활용하여 해당 구조를 확장한 것이다.
