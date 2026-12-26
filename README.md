# mannequin-sprite-gen

원화 한 장으로 8방향 2D 동작 스프라이트를 만드는 AI 코딩 도구용 스킬입니다. 3D 마네킹으로 동작을 먼저 짜고, 그 위에 그림 AI로 원화를 입힙니다.

| 마네킹 | 완성 |
|---|---|
| ![내디뎌 베기 마네킹](examples/step-slash/result/mannequin.gif) | ![내디뎌 베기 완성](examples/step-slash/result/preview.gif) |
| ![공중제비 베기 마네킹](examples/flip-slash/result/mannequin.gif) | ![공중제비 베기 완성](examples/flip-slash/result/preview.gif) |

위는 여덟 방향 내디뎌 베기, 아래는 공중제비 베기입니다. 공중제비는 두 방향(동쪽, 남동쪽)만 그렸습니다. 캐릭터는 이 스킬을 시험하려고 새로 만들었고, 그림은 AI로 만들었습니다.

## 설치

1. PowerShell이나 터미널에서 쓰는 도구에 맞는 한 줄을 실행합니다.

   Claude Code

   ```
   git clone https://github.com/banbo-ai/mannequin-sprite-gen "$HOME/.claude/skills/mannequin-sprite-gen"
   ```

   Codex

   ```
   git clone https://github.com/banbo-ai/mannequin-sprite-gen "$HOME/.agents/skills/mannequin-sprite-gen"
   ```

   git을 쓰지 않는다면 이 화면 위쪽의 **Code → Download ZIP**으로 받아 압축을 풉니다. 폴더 이름 끝에 붙은 `-main`을 지워 `mannequin-sprite-gen`으로 바꾼 뒤, 위와 같은 `skills` 폴더에 넣습니다.
2. `pip install numpy pillow scipy`
3. 받은 폴더에서 `python scripts/selftest.py`를 돌려 "모두 통과"가 나오는지 봅니다. 그림을 만들지 않습니다.

그림 단계에는 이미지 생성이 되는 [Codex CLI](https://github.com/openai/codex)나 Antigravity CLI(`agy`)와 로그인이 필요하고, 쓰는 계정의 한도를 씁니다. Antigravity로 그리려면 `draw.py` 명령 끝에 `--agy`를 붙입니다. 다른 그림 도구를 쓴다면 `--print`로 지시문만 뽑아 쓸 수 있습니다. 다만 다른 도구로는 시험하지 않았습니다.

## 쓰는 법

AI에게 이렇게 부탁합니다.

> mannequin-sprite-gen 스킬로 `내원화.png` 캐릭터의 한 번 베기 동작을 만들어 줘. 마네킹 동작부터 보여 주고, 내가 좋다고 하면 그림을 그려.

직접 돌리는 순서는 [SKILL.md](SKILL.md)에, 동작을 잘 만드는 요령과 실패 사례는 [배운 것들](references/lessons.md)에 있습니다.

## 들어 있는 것

| 파일 | 하는 일 |
|---|---|
| `scripts/mannequin.py` | 마네킹 동작 미리보기, 안내 그림, 체형 비교 |
| `scripts/draw.py` | 지시문을 만들고 그림 AI를 부름 |
| `scripts/bake.py` | 칸을 자르고 크기와 발 위치를 맞춰 시트로 만듦 |
| `scripts/steady.py` | 이어 재생할 때의 깜박임을 줄임. `bake.py`가 알아서 부름 |
| `scripts/check.py` | 다시 볼 칸과 깜박이는 칸을 골라 주고, 그림과 마네킹을 나란히 놓은 확인 그림을 만듦 |
| `scripts/selftest.py` | 그림 없이 설치 확인 |
| `templates/` | 그림 AI에게 보내는 지시문 틀 |
| `examples/step-slash/` | 16칸 내디뎌 베기 예시. 완성한 시트는 `result/sheet/`에 있음 |
| `examples/flip-slash/` | 16칸 공중제비 베기 예시. 마네킹은 여덟 방향, 완성한 시트는 두 방향 |

## 확인 그림

`check.py`를 돌리면 방향마다 이런 그림이 나옵니다. 위가 완성한 그림, 아래가 마네킹입니다. 주황 테두리는 칼이 몸에 가려져 자동으로 재지 못한 칸이라, 사람이 직접 봐야 합니다.

![뒷모습 16칸의 확인 그림](examples/step-slash/result/look_N.png)

## 알아 둘 점

- 한 번에 완성되지 않습니다. 장마다 비율이나 칼이 틀릴 수 있어, 겹쳐 본 그림을 보고 틀린 장만 다시 그려야 합니다. 예시의 16장을 얻으려고 39장을 그렸습니다. 여기에 방향 기준 그림 한 장이 더 들었습니다. 같은 순서로 만든 게임 검술 두 개는 56장과 64장짜리였고, 각각 131장과 130장을 그렸습니다.
- 오른손 무기 하나를 든 사람형 캐릭터에 맞춰져 있습니다. 두 손 무기와 긴 망토는 다루지 못합니다.
- 공중제비는 두 방향 32칸을 Antigravity로 그려 확인했습니다. 나머지 여섯 방향은 그려 보지 않았습니다.
- 칼을 휘두르는 그림은 그림 서비스의 안전 필터에 막힐 때가 있습니다. 예시를 만들 때도 네 번 막혔습니다.
- 예시도 완벽하지 않습니다. `check.py`가 128칸에서 다시 볼 것 17개를 적고, 칼이 가려져 재지 못한 13칸을 따로 알립니다. 남동쪽 13번과 남서쪽 9번 칸은 디딘 발이 키의 3~5% 밀리고, 서쪽 3번 칸은 머리 뒤로 넘긴 손이 가늘게만 보입니다. 게임에 넣을 그림이라면 더 다듬어야 합니다.
- 그림 AI는 칸마다 새로 그리므로 그대로 이어 붙이면 깜박입니다. 색, 크기, 머리는 `bake.py`가 맞추지만 옷 주름과 손 모양은 칸마다 조금씩 다릅니다. 머리를 한 장으로 통일하므로 머리카락이 날리거나 표정이 바뀌지 않습니다. 필요하면 끌 수 있습니다. 잰 값은 [배운 것들](references/lessons.md)에 있습니다.
- 내디뎌 베기의 완성 그림은 마네킹에 손을 만들기 전에 그렸습니다.
- 권리를 가진 원화만 쓰세요.
- Windows 11, Python 3.11에서만 시험했습니다.

## 라이선스

[MIT](LICENSE). 자유롭게 쓰고 고치고 나눠도 됩니다. 이 스킬로 만든 그림의 권리는 원화와 그림 서비스의 약관을 따릅니다.

공중제비 베기는 직접 만들던 게임의 동작을 옮긴 것입니다. 그 동작을 만들 때 [Quaternius Universal Animation Library](https://quaternius.com/packs/universalanimationlibrary.html)와 [2편](https://quaternius.com/packs/universalanimationlibrary2.html)(둘 다 CC0 1.0)의 한손검 동작을 참고했습니다. 원본 파일은 이 저장소에 들어 있지 않습니다.
