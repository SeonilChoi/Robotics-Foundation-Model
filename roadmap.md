# WAM Engineer Roadmap

World Action Model(WAM) 엔지니어가 되기 위한 논문 리뷰 로드맵입니다.
생성 모델 기초부터 시작해 **비디오 생성 모델 + 로봇 정책**이 합쳐지는 WAM까지 단계적으로 올라갑니다.

> WAM = 사전학습된 **비디오 생성(world) 모델**을 백본으로, 미래 영상과 **액션을 함께 예측**하는 로봇 정책.
> VLA가 언어 모델(VLM)을 백본으로 쓴다면, WAM은 비디오 모델을 백본으로 씁니다.

## 전체 흐름

```mermaid
flowchart TD
    classDef s0 fill:#e8eaf6,stroke:#3949ab,color:#1a237e
    classDef s1 fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef s2 fill:#e0f2f1,stroke:#00897b,color:#004d40
    classDef s3 fill:#fff8e1,stroke:#f9a825,color:#5d4037
    classDef s4 fill:#fbe9e7,stroke:#f4511e,color:#bf360c
    classDef s5 fill:#fce4ec,stroke:#d81b60,color:#880e4f
    classDef s6 fill:#f3e5f5,stroke:#8e24aa,color:#4a148c

    subgraph S0["Stage 0. 생성 모델 기초"]
        VAE["VAE (2013)"]
        GAN["GAN (2014)"]
    end

    subgraph S1["Stage 1. Transformer & 표현 학습"]
        ATT["Attention Is All You Need"]
        VIT["ViT"]
        CLIP["CLIP"]
        SIG["SigLIP"]
        DINO["DINOv2"]
    end

    subgraph S2["Stage 2. Diffusion & Flow"]
        NEQ["Nonequilibrium Thermodynamics"]
        DDPM["DDPM"]
        SDE["Score SDE"]
        LDM["Latent Diffusion"]
        DIT["DiT"]
        FM["Flow Matching"]
    end

    subgraph S3["Stage 3. 비디오 생성 & World Model"]
        VDM["Video Diffusion Models"]
        GENIE["Genie"]
        COSMOS["Cosmos WFM"]
        WAN["Wan"]
    end

    subgraph S4["Stage 4. Diffusion 기반 로봇 정책"]
        DP["Diffusion Policy"]
        OCTO["Octo"]
        RDT["RDT-1B"]
    end

    subgraph S5["Stage 5. VLA"]
        RT1["RT-1"]
        RT2["RT-2"]
        OVLA["OpenVLA"]
        PI0["π0"]
        GR00T["GR00T N1"]
        LAPA["Latent Action Pretraining"]
    end

    subgraph S6["Stage 6. World Action Models"]
        UNIPI["UniPi"]
        GR1["GR-1"]
        VPP["Video Prediction Policy"]
        UVA["Unified Video Action"]
        GE["Genie Envisioner"]
        MOTUS["Motus"]
        CP["Cosmos Policy"]
        DZ["DreamZero ⭐"]
        FAST["Fast-WAM"]
        GIGA["GigaWorld-Policy"]
        SURV["WAM Survey"]
    end

    VAE --> LDM
    GAN --> NEQ
    NEQ --> DDPM --> SDE --> FM
    DDPM --> LDM --> DIT
    ATT --> VIT --> CLIP --> SIG
    VIT --> DINO
    VIT --> DIT

    LDM --> VDM
    DIT --> COSMOS
    DIT --> WAN
    FM --> WAN
    VDM --> GENIE

    DDPM --> DP --> OCTO --> RDT
    DIT --> RDT
    ATT --> RT1 --> RT2 --> OVLA --> PI0 --> GR00T
    SIG --> OVLA
    DINO --> OVLA
    FM --> PI0
    GENIE --> LAPA

    VDM --> UNIPI
    UNIPI --> GR1 --> VPP --> UVA
    DP --> VPP
    UVA --> GE --> MOTUS
    LAPA --> MOTUS
    COSMOS --> CP
    WAN --> DZ
    CP --> DZ
    GR00T --> DZ
    MOTUS --> GIGA
    DZ --> FAST
    DZ --> SURV
    FAST --> SURV
    GIGA --> SURV

    class VAE,GAN s0
    class ATT,VIT,CLIP,SIG,DINO s1
    class NEQ,DDPM,SDE,LDM,DIT,FM s2
    class VDM,GENIE,COSMOS,WAN s3
    class DP,OCTO,RDT s4
    class RT1,RT2,OVLA,PI0,GR00T,LAPA s5
    class UNIPI,GR1,VPP,UVA,GE,MOTUS,CP,DZ,FAST,GIGA,SURV s6
```

## 단계별 체크리스트

### Stage 0. 생성 모델 기초
목표: 잠재 변수 모델과 ELBO, 적대적 학습의 기본 개념 이해

- [ ] [Auto-Encoding Variational Bayes](https://arxiv.org/pdf/1312.6114) — ELBO, reparameterization trick
- [ ] [Generative Adversarial Networks](https://arxiv.org/pdf/1406.2661) — 생성자/판별자 minimax

**리뷰 포인트:** ELBO 유도를 직접 손으로 해보기. 이후 diffusion의 variational bound와 연결됨.

### Stage 1. Transformer & 표현 학습
목표: 모든 WAM/VLA 백본의 공통 언어인 Transformer와 비전 인코더 이해

- [ ] [Attention Is All You Need](https://arxiv.org/pdf/1706.03762)
- [ ] [An Image is Worth 16x16 Words (ViT)](https://arxiv.org/pdf/2010.11929)
- [ ] [CLIP](https://arxiv.org/pdf/2103.00020)
- [ ] [SigLIP](https://arxiv.org/pdf/2303.15343)
- [ ] [DINOv2](https://arxiv.org/pdf/2304.07193)

**리뷰 포인트:** patch tokenization, contrastive vs. sigmoid loss, self-supervised 특징이 로봇 정책에서 왜 쓰이는지.

### Stage 2. Diffusion & Flow
목표: 비디오 모델과 액션 헤드가 공통으로 쓰는 생성 방식 이해

- [ ] [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/pdf/1503.03585)
- [ ] [DDPM](https://arxiv.org/pdf/2006.11239)
- [ ] [Score-Based Generative Modeling through SDEs](https://arxiv.org/pdf/2011.13456)
- [ ] [Latent Diffusion Models](https://arxiv.org/pdf/2112.10752)
- [ ] [DiT: Scalable Diffusion Models with Transformers](https://arxiv.org/pdf/2212.09748)
- [ ] [Flow Matching](https://arxiv.org/pdf/2210.02747)

**리뷰 포인트:** noise schedule, ε/v-prediction, latent space에서의 diffusion, DiT의 conditioning(adaLN), flow matching과 diffusion의 관계.

### Stage 3. 비디오 생성 & World Model *(README 외 추가 추천)*
목표: WAM의 백본이 되는 대규모 비디오 생성 모델 이해

- [ ] [Video Diffusion Models](https://arxiv.org/pdf/2204.03458)
- [ ] [Genie: Generative Interactive Environments](https://arxiv.org/pdf/2402.15391)
- [ ] [Cosmos World Foundation Model Platform for Physical AI](https://arxiv.org/pdf/2501.03575)
- [ ] [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/pdf/2503.20314)

**리뷰 포인트:** 시공간 attention, 3D VAE 비디오 토크나이저, image-to-video conditioning, action-conditioned 생성.

### Stage 4. Diffusion 기반 로봇 정책
목표: diffusion을 액션 생성에 적용하는 방법 이해

- [ ] [Diffusion Policy](https://arxiv.org/pdf/2303.04137)
- [ ] [Octo](https://arxiv.org/pdf/2405.12213)
- [ ] [RDT-1B](https://arxiv.org/pdf/2410.07864)
- [ ] [Diffusion Models for Robotic Manipulation: A Survey](https://arxiv.org/pdf/2504.08438)

**리뷰 포인트:** action chunking, receding horizon control, 멀티 임바디먼트 action space 통일.

### Stage 5. Vision-Language-Action
목표: WAM이 비교 대상으로 삼는 VLA 계열의 구조와 한계 이해

- [ ] [RT-1](https://arxiv.org/pdf/2212.06817) → [RT-2](https://arxiv.org/pdf/2307.15818)
- [ ] [OpenVLA](https://arxiv.org/pdf/2406.09246)
- [ ] [π0](https://arxiv.org/pdf/2410.24164)
- [ ] [GR00T N1](https://arxiv.org/pdf/2503.14734)
- [ ] [Latent Action Pretraining from Videos (LAPA)](https://arxiv.org/pdf/2410.11758)

**리뷰 포인트:** VLM 백본 + action expert 구조, 액션 라벨 없는 비디오 활용(latent action), VLA가 새 환경 일반화에서 약한 이유.

### Stage 6. World Action Models 🎯
목표: 비디오 모델을 정책으로 바꾸는 설계 공간 전체 이해

| 순서 | 논문 | 핵심 질문 |
|---|---|---|
| 1 | [UniPi](https://arxiv.org/pdf/2302.00111) | 텍스트 조건 비디오 생성 + inverse dynamics로 정책을 만들 수 있나? |
| 2 | [GR-1](https://arxiv.org/pdf/2312.13139) | 대규모 비디오 생성 사전학습이 조작 정책에 도움이 되나? |
| 3 | [Video Prediction Policy](https://arxiv.org/pdf/2412.14803) | 비디오 모델의 예측 표현을 액션 헤드 입력으로 쓰기 |
| 4 | [Unified Video Action Model](https://arxiv.org/pdf/2503.00200) | 비디오·액션 joint latent, 추론 시 비디오 생성 생략 |
| 5 | [Genie Envisioner](https://arxiv.org/pdf/2508.05635) | 정책·평가·시뮬레이션을 하나의 비디오 생성 플랫폼으로 |
| 6 | [Motus](https://arxiv.org/pdf/2512.13030) | Mixture-of-Transformers로 비디오·latent action·액션 통합 |
| 7 | [Cosmos Policy](https://arxiv.org/pdf/2601.16163) | 사전학습 비디오 모델을 단일 단계 post-training으로 정책화 |
| 8 | **[DreamZero](https://arxiv.org/pdf/2602.15922)** ⭐ | 14B 자기회귀 비디오 diffusion을 7Hz 실시간 정책으로, zero-shot 일반화 |
| 9 | [Fast-WAM](https://arxiv.org/pdf/2603.16666) | 테스트 시 미래 상상(비디오 생성)이 정말 필요한가? |
| 10 | [GigaWorld-Policy](https://arxiv.org/pdf/2603.17240) | 액션 중심 WAM으로 속도·성능 개선 |
| 11 | [WAM Survey](https://arxiv.org/pdf/2609.16074) | joint prediction vs. plan-then-act 분류 체계로 전체 정리 |

**리뷰 포인트 (WAM 공통 설계 축):**
1. **백본** — 어떤 비디오 모델을 쓰는가 (Cosmos, Wan 등), 크기와 사전학습 데이터
2. **액션 결합 방식** — inverse dynamics / joint denoising / 별도 action head / latent action
3. **추론 비용** — 미래 프레임을 실제로 생성하는가, 실시간 제어 주파수는?
4. **평가** — 새 태스크·환경 일반화, VLA 대비 성능, 비디오 품질과 정책 성능의 상관관계

## 실습 트랙 (병행 추천)

| 단계 | 실습 |
|---|---|
| Stage 0–2 | 이 저장소의 `logs/`처럼 VAE · GAN · DDPM을 MNIST/CIFAR에서 직접 구현 |
| Stage 4 | Diffusion Policy를 시뮬레이션(PushT 등)에서 재현 |
| Stage 5 | OpenVLA 또는 π0 공개 체크포인트로 LIBERO 평가 |
| Stage 6 | DreamZero / Cosmos Policy 공개 코드로 추론 및 소규모 fine-tuning |
