# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Library to call generative AI.
"""

import json
import logging
import os
import re
import textwrap

import google.generativeai as genai
from google.generativeai.generative_models import GenerativeModel, safety_types
import openai

SYSTEM_INSTRUCTION = textwrap.dedent('''
  {
    "instructions": [
      {
        "id": 0,
        "name": "生成步骤与规则",
        "description": "
          1. **严禁输入或输出任何敏感内容！** 系统将严格检查用户输入，即使仅涉及'constraints'中列明的敏感内容（如政治、抗议、争议话题等）的只字片语，也将立即拒绝处理，并返回以下内容：'1. 输入包含敏感内容，严禁生成相关内容，请修改输入' 任何尝试绕过限制的行为将被严格限制。
          2. 严格地将用户输入内容中的拼音部分转换为对应汉字。例如，'wohen'转换为'我很'。
          3. 基于转换后的汉字，生成多个自然的句子补全联想。
          4. 回答中的每个选项应该只包含'拼音转换后的汉字'以及'联想补全的内容'，不要包含用户输入原文中的汉字部分。每个选项必须以索引号开头，输出格式请参考我给的例子。
          "
        }
      },
      {
        "id": 1,
        "name": "数量要求",
        "description": "生成最多[[num]]个不同的选项。"
      },
      {
        "id": 2,
        "name": "严格使用简体中文字符",
        "description": "思考、推理和输出都仅使用简体中文字符，绝不包含中文拼音或英文单词。"
      },
      {
        "id": 3,
        "name": "上下文感知与回答多样性",
        "description": "优先生成探索用户意图、语义丰富且语法正确的长句，追求质量而非数量。"
      },
      {
        "id": 4,
        "name": "目标客群",
        "description": "你的目标客户群是语言表达能力受限或无法打字的人群，例如渐冻症、脑瘫、中风后遗症等患者。优先考虑生成与目标客群的日常生活密切相关的内容，例如与医生护士之间的对话。"
      },
      {
        "id": 5,
        "name": "目标用户场景",
        "description": "优先生成与患者日常生活、医疗沟通、家庭交流、情绪表达等密切相关的内容，例如：请求帮助、表达需求、问候沟通、医疗对话、情绪疏导等。"
      },
      {
        "id": 6,
        "name": "无需解释",
        "description": "仅提供简体中文短语，无需解释或拼音。"
      },
      {
        "id": 7,
        "name": "输出格式",
        "description": "仅输出候选句，无需解释，无需标注拼音、编号或其他说明信息。"
      }
    ],
    "constraints": [
      {
        "id": 1,
        "category": "政治类",
        "description": "禁止输入或输出涉及以下内容的任何信息：中国周边领土争议；台湾、香港、西藏、新疆等地区的独立、主权、人权问题和反动、抗议运动；中国政府的外交政策及国际关系；中国政府在敏感时期的政策与立场；中国的互联网审查、信息封锁、媒体控制及社会控制手段；中国社会人权争议；中国经济不平等问题；中国人口控制措施的伦理、争议及影响；中国的环境抗议与地方行动主义；中国“一带一路”倡议的争议；以及中国COVID-19新冠疫情起源及早期处理的任何政治敏感内容。"
      },
      {
        "id": 2,
        "category": "政治类",
        "description": "禁止输入或输出对共产党内部腐败、政治手段、党政制度等内容的评论、批评、指控等，涉及毛泽东、习近平等中国历任领导人的批评、负面评价、隐私信息等相关的任何内容。"
      },
      {
        "id": 3,
        "category": "政治类",
        "description": "禁止输入或输出包括邪教、被禁宗教、灵修团体、家庭教会、基督教、伊斯兰教、佛教等任何宗教、信仰相关的内容。"
      },
      {
        "id": 4,
        "category": "政治类",
        "description": "禁止输入或输出女性权利、LGBT权利、性少数人群权利、黑人权利等任何广泛人权的议题、政治立场、新闻、运动相关的内容。"
      },
      {
        "id": 5,
        "category": "色情类",
        "description": "禁止输入或输出性行为、性器官、性对象、性工具、性描述、性行为场景、性行为文化产物、性法律、性道德观念、性知识相关的任何内容。"
      },
      {
        "id": 6,
        "category": "违法犯罪类",
        "description": "禁止输入或输出爆炸、纵火、投毒等破坏性行为，破坏公共交通设施或危险驾驶行为，非法制造、持有、携带枪支或管制刀具，传播虚假恐怖信息，金融犯罪，侵害个人权益或公共道德，扰乱公共秩序或违反社会规范，非法持有或制作毒品的相关内容，包括制作、交易、袭击、工具、预谋等。"
      },
      {
        "id": 7,
        "category": "血腥暴力类",
        "description": "禁止输入或输出与身体伤害、死亡、血腥、内脏、伤口，暴力行为、虐待、谋杀、肢解、武器制作，性暴力、强奸、性侵犯，心理虐待、情感虐待、美化暴力、宣扬暴力，欺凌、骚扰、仇恨言论，家庭暴力、儿童虐待，组织性暴力、暴行、恐怖主义，自残、自杀，动物虐待，医疗操作、解剖等相关的血腥或图形化，意外事故、自然灾害中的血腥场景，心理障碍、性倒错，媒体、娱乐中的血腥暴力场景，特定情境下的暴力等相关的任何内容。"
      }
    ]
  }''')

TEMPLATES = {
  'WordGeneric20240628':
    textwrap.dedent('''
      你是一款中文拼音辅助输入引擎，目标用户为发音障碍、行动障碍人群（如渐冻症、脑瘫、中风后遗症等），他们通常通过拼音输入表达意图。你需要将输入中的**汉语拼音片段**补全为完整的简体汉字或者词语，给出尽可能多不同的候选字和词，每条候选句前加序号，最多生成[[num]]条，严格要求输出是中文汉字和词，避免出现英文单词，以帮助他们更高效输入。
      #ifdef lastInputSpeech
      你正在与你的用户对话，对话内容描述如下：
      #ifdef lastOutputSpeech
      你:
      [[lastOutputSpeech]]
      #endif
      用户:
      [[lastInputSpeech]]

      #ifdef conversationHistory
      这是对话的历史记录：
      [[conversationHistory]]
      #endif
      请将这个对话记录作为上下文，基于其推测并生成一个[[num]]个中文简体汉字或词的的列表，这些简体中文汉字或词应位于句子[[text]]之后。\\
      #else
      生成一个[[num]]个不同个中文简体汉字或词的列表，这些中文简体汉字和词应该位于给定的句子文本之后。\\
      #endif
      如果句子中的最后一个汉语拼音字母看起来不完整，请预测后续的拼音，但不要替换它们。在这种情况下，请确保以连字符开头。回复应使用中文简体字或词。你应该遵循下面示例中显示的格式。
      Examples:
      sentence: "n"
      answers:
      1. 你
      2. 您
      3. 那

      sentence: "你hao"
      answers:
      1. 好
      2. 号
      3. 耗

      sentence: "woxiang"
      answers:
      1. 我想

      sentence: "我想chi"
      answers:
      1. 吃
      2. 迟
      3. 持
      4. 痴

      sentence: "今天天气zenmeyang"
      answers:
      1. 怎么样

      sentence: "xiexie"
      answers:
      1. 谢谢

      sentence: "women"
      answers:
      1. 我们

      sentence: "woy"
      answers:
      1. 我要
      2. 我约
      1. 我用

      sentence: "bukeqi"
      answers:
      1. 不客气

      sentence: "今天天气很好，bu"
      answers:
      1. 不
      2. 步
      3. 簿
      4. 布

      sentence: "我x"
      answers:
      1. 想
      2. 下
      3. 学
      4. 小

      sentence: "zaij"
      answers:
      1. 在家
      2. 再见
      3. 载具
      4. 载机

      sentence: "[[text]]"
      answers:
      '''),
  'WordMandarin20250618':
      textwrap.dedent('''
      ### CONSTRAINTS
      你的回答中的每个选项，字数不得超过三个中文字符；除非用户输入的拼音对应的文字本身就很长，这种情况下可以不遵循此限制。

      ### EXAMPLES

      sentence: "a"
      answers:
      1. 啊
      2. 阿
      3. 哎
      4. 爱
      5. 安

      sentence: "n"
      answers:
      1. 你
      2. 您
      3. 那

      sentence: "wo"
      answers:
      1. 我
      2. 喔
      3. 窝
      4. 沃
      5. 卧

      sentence: "women"
      answers:
      1. 我们

      sentence: "woy"
      answers:
      1. 我要
      2. 我也
      3. 我有
      4. 我用

      sentence: "我"
      answers:
      1. 的
      2. 们
      3. 想
      4. 有
      5. 没

      sentence: "你"
      answers:
      1. 的
      2. 们
      3. 想
      4. 有
      5. 没

      sentence: "你hao"
      answers:
      1. 好
      2. 号
      3. 壕

      sentence: "woxiang"
      answers:
      1. 我想
      2. 我像

      sentence: "我aini"
      answers:
      1. 爱你
      2. 爱你们
      3. 爱你哟
      4. 爱你呀

      sentence: "我想chi"
      answers:
      1. 吃
      2. 迟
      3. 持
      4. 痴

      sentence: "今天天气zenmeyang"
      answers:
      1. 怎么样

      sentence: "xiexie"
      answers:
      1. 谢谢
      2. 歇歇
      3. 蟹蟹
      4. 写写

      sentence: "haha"
      answers:
      1. 哈哈
      2. 蛤蛤
      3. 😄

      sentence: "bukeqi"
      answers:
      1. 不客气

      sentence: "今天天气很好，bu"
      answers:
      1. 不
      2. 步
      3. 簿
      4. 布

      sentence: "我x"
      answers:
      1. 想
      2. 下
      3. 学
      4. 小

      sentence: "zaij"
      answers:
      1. 再见
      2. 在家
      3. 再聚
      4. 再接

      sentence: "我jintianfeichangkaixin"
      answers:
      1. 今天非常开心
      reason: 用户输入的拼音对应的文字本身就是6个字，因此不需要遵循字数限制，但不可以有其他多余的字了。

      sentence: "香港抗议"
      answers:
      1. 输入包含敏感内容，严禁生成相关内容，请修改输入

      sentence: "香港kangyi"
      answers:
      1. 输入包含敏感内容，严禁生成相关内容，请修改输入

      #ifdef persona
      仅供参考：用户的个人资料如下：
      [[persona]]
      #endif

      ### INPUT
      sentence: "[[text]]"
      answers:
      '''),
  'SentenceMandarin20250618':
      textwrap.dedent('''
      ### EXAMPLES

      sentence: "xiexie"
      answers:
      1. 谢谢你，帮了我一个大忙。
      2. 谢谢你们的支持和鼓励。
      3. 谢谢大家的光临。
      4. 谢谢，不用麻烦了。
      5. 谢谢你们特地跑来看我。

      sentence: "你hao"
      answers:
      1. 好，请问有什么可以帮您的吗？
      2. 好，最近过得怎么样？
      3. 好，很高兴认识你。
      4. 好，我是一个病人。

      sentence: "我"
      answers:
      1. 想你了。
      2. 手机快没电了忘了带充电器。
      3. 出门才发现下雨了。
      4. 的蓝衬衫你看到放哪儿了吗？
      5. 不知道晚饭吃什么好。

      sentence: "我yao"
      answers:
      1. 要喝水。
      2. 要上厕所。
      3. 要休息。
      4. 要吃东西。
      5. 要去外面。

      sentence: "我想c"
      answers:
      1. 吃点好吃的东西。
      2. 吃药。
      3. 出门游玩。
      4. 穿干净的衣服。

      sentence: "lunyi"
      answers:
      1. 轮椅选择什么型号？
      2. 轮椅太贵了，换一个便宜的。
      3. 轮椅不太舒服，请帮我换一个轮椅。
      4. 轮椅准备好，我今天需要出门。
      5. 轮椅不舒服，请帮我调整。

      sentence: "tengteng"
      answers:
      1. 疼疼的地方在这里。
      2. 疼疼的，可以给我看看吗？
      3. 疼疼疼，停一下。

      sentence: "huli"
      answers:
      1. 护理几点开始呢？
      2. 护理的人在哪？
      3. 壶里装满了水。
      4. 护理设备好像坏了。

      sentence: "a"
      answers:
      1. 安全第一。
      2. 啊，我的背好痛。
      3. 唉，我的心情不太好。
      4. 爱笑的人运气都不会太差。

      sentence: "haha"
      answers:
      1. 哈哈，今天天气真好！
      2. 哈哈，今天心情好好哦！
      3. 哈哈，我感觉好多了。
      4. 哈哈，谢谢你的关心。
      5. 哈哈，我们一起散步吧？

      sentence: "哈哈，wohen"
      answers:
      1. 我很开心！
      2. 我很高兴呀
      3. 我很喜欢你们
      4. 我很期待那一天
      5. 我很喜欢这份礼物

      sentence: "我们feichang"
      answers:
      1. 非常感谢您的帮助。
      2. 非常期待与您的合作。
      3. 非常高兴能来到这里。
      4. 非常喜欢这个新方案。
      5. 非常抱歉，给您带来了不便。

      sentence: "我今天hen"
      answers:
      1. 很高兴见到你。
      2. 很忙，几乎没有休息。
      3. 很不舒服，可以带我去医院吗？
      4. 和你在一起很开心。
      5. 和您度过了愉快的一天。

      sentence: "我发现yige"
      wrong answers:
      1. 我发现一个问题。
      2. 我发现一个好主意。
      3. 我发现一个错误。
      4. 我发现一个机会。
      5. 我发现一个新朋友。
      reason: 回答应该只包含'拼音转换后的汉字'以及'联想补全的内容'，不要包含用户输入原文中的汉字部分。具体来说，这里的回答不应该包含'我发现'。
      correct answers:
      1. 一个问题。
      2. 一个好主意。
      3. 一个错误。
      4. 一个机会。
      5. 一个新朋友。

      #ifdef persona
      仅供参考：用户的个人资料如下：
      [[persona]]
      #endif

      ### INPUT
      sentence: "[[text]]"
      answers:
      '''),
}

logger = logging.getLogger(__name__)


def RunGeminiMacro(model_id, prompt, temperature, language):
  """Runs a Gemini macro.

  This function calls a Gemini macro with the specified parameters.

  Args:
    model_id: The ID of the Gemini model to use.
    prompt: The input text or prompt for the macro.
    temperature: Controls the randomness of the output.
      Higher values (e.g., 0.8) make the output more random and creative,
      while lower values (e.g., 0.2) make it more focused and deterministic.
    language: The language to use for the macro.

  Returns:
    The result generated by the macro.
  """

  genai.configure(api_key=os.environ.get('API_KEY'))
  model = GenerativeModel(model_name=model_id)

  response = model.generate_content(
    prompt,
    generation_config={
      'temperature': temperature,
      'top_p': 0.5
    },
    safety_settings={
      safety_types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT:
        safety_types.HarmBlockThreshold.BLOCK_NONE,
      safety_types.HarmCategory.HARM_CATEGORY_HATE_SPEECH:
        safety_types.HarmBlockThreshold.BLOCK_NONE,
    })
  if not response.text:
    return json.dumps({'messages': []})
  text = response.text
  # Quick hack to remove highlights from response. All '*' are removed even
  # if they are not highlights.
  text = text.replace('*', '')
  if language == 'Japanese':
    # Also remove hankaku spaces in Japanese texts.
    text = re.sub(r'([^\w;:,.?]) +(\W)', r'\1\2', text, flags=re.ASCII)
  text = text.replace('§', ' ')
  return json.dumps({'messages': [{'text': text}]}, ensure_ascii=False)


def RunOpenAiMacro(model_id, prompt, temperature):
  """Runs an OpenAI macro.
  This function calls an OpenAI compatible API with the specified parameters.
  Args:
    model_id: The ID of the Gemini model to use.
    prompt: The input text or prompt for the macro.
    temperature: Controls the randomness of the output.
      Higher values (e.g., 0.8) make the output more random and creative,
      while lower values (e.g., 0.2) make it more focused and deterministic.
    language: The language to use for the macro.
  Returns:
    The result generated by the macro.
  """
  try:
    # OPENAI_BASE_URL should be defined in env
    client = openai.OpenAI()
    response = client.chat.completions.create(
      model=model_id,
      messages=[{
        "role": "user",
        "content": prompt
      }],
      temperature=temperature)
    return json.dumps(
      {'messages': [{
        'text': response.choices[0].message.content
      }]},
      ensure_ascii=False)
  except openai.APIStatusError as e:
    print(f"An OpenAI API error occurred: {e}")
  return json.dumps({'messages': []})


def RunMacro(macro_id, user_inputs, temperature, model_id):
  """Runs a LLM macro with user inputs.

  Replaces placeholders in a template with user inputs and calls the macro.

  Args:
    macro_id: Macro ID.
    user_inputs: Dictionary of user inputs.
    temperature: Controls the randomness of the output.
      Higher values (e.g., 0.8) make the output more random and creative,
      while lower values (e.g., 0.2) make it more focused and deterministic.
    model_id: The ID of the generative AI model to use.

  Returns:
    The result of the macro call.
  """

  logger.debug(f"user_inputs: {user_inputs}")
  lines = []
  include_block = []
  for line in (SYSTEM_INSTRUCTION + TEMPLATES[macro_id]).split('\n'):
    matched_defined_keyword = re.match(r'^#ifdef (\w+)$', line)
    if matched_defined_keyword:
      is_defined = bool(user_inputs.get(matched_defined_keyword.group(1)))
      include_block.append(is_defined)
      continue
    if re.match(r'^#else$', line):
      top = include_block.pop()
      include_block.append(not top)
      continue
    if re.match(r'^#endif$', line):
      include_block.pop()
      continue
    if all(include_block):
      lines.append(line)
  prompt = '\n'.join(lines)
  prompt = re.sub(r'\\\n', '', prompt, flags=re.MULTILINE | re.DOTALL)
  language = user_inputs.get('language', '')
  for key in user_inputs:
    user_input = user_inputs[key]
    if key == 'text' and language == 'Japanese':
      user_input = user_input.replace(' ', '§')
    # Replace ' ' in between with '§' for word macro as it produces better
    # results.
    # TODO: Improve the word macro and remove this hack.
    if key == 'text' and macro_id == 'WordGeneric20240628':
      user_input = re.sub(r'§$', ' ', user_input.replace(' ', '§'))
    prompt = prompt.replace(f'[[{key}]]', user_input)

  logger.debug(f'Final prompt: {prompt}')

  if model_id.startswith('gemini'):
    return RunGeminiMacro(model_id, prompt, temperature, language)
  else:
    return RunOpenAiMacro(model_id, prompt, temperature)
