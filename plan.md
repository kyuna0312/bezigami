# Senga — Аниме / Манга дүр зурдаг AI · Хөгжүүлэлтийн төлөвлөгөө

> **Нэг өгүүлбэрээр:** Бэлэн зураг "үйлдвэрлэдэг" (generate) систем биш — харин **координатын хавтгай дээр зураас нэг бүрчлэн зурдаг**, хар шугаман (манга / line art) бүтээлийг хүнтэй хамтран бүтээдэг AI.

---

## 1. Төслийн зорилго

Бүтээх зүйл: аниме/манга дүрийг **зураас дараалуулан** канвас дээр зурдаг AI. Хоёр оролтын горимтой:

- **Горим A — Зургаас:** бэлэн аниме зураг өгөхөд түүнийг цэвэр хар шугам болгож, канвас дээр зураас зураасаар дахин зурна.
- **Горим B — Текстээс:** текстийг үнэлж **ойролцоо бүдүүвч дүр (scaffold)** гаргана → хэрэглэгч өөрийн гараар нэмж/засаж хамтран зурна → AI туслана (human-in-the-loop).

Энэ нь юу **БИШ** вэ: text-to-image diffusion шиг бэлэн зураг шууд буудаг хэрэгсэл биш. Энд гол үнэ цэнэ нь *зурах процесс* ба *хүний бүтээлч хяналт* юм.

---

## 2. Төслийн нэр

Ажлын нэр: **Senga** (線画 — "шугаман зураг / line art"). Богино, утга төгс, аниме-д тохирно.

Бусад сонголтууд:
- **InkPath** — бэх + вектор "path", техник ба уран сайхны давхар утга.
- **Aibou** (相棒, "хамтрагч") — хүн+AI хамтран зурах мөн чанарыг онцолно.
- **Bézigami** — Bézier + 紙 (цаас), вектор зураас + аниме хэв маяг.
- **Kakeru** (描ける, "зурж чадна") — энгийн, эерэг.

---

## 3. Үндсэн архитектурын зарчим

Бүх зүйл **нэг дүрслэл** дээр нэгддэг: координатаар тодорхойлогдсон **Bézier зураасны олонлог**, түүнийг **differentiable renderer (diffvg)**-ээр оптимизац хийж, эрэмбээр нь канвас дээр буудаг.

- "Координатын хавтгай" = зураас бүр x,y цэгүүдээр тодорхойлогддог вектор зам. Хэрэглэгчийн гар зураас ч мөн адил — тэгэхээр хүн ба AI **нэг л канвас, нэг л дүрслэл** дээр ажиллана.
- Хоёр горим хоёулаа эцэст нь "эрэмбэлэгдсэн зураас" болж энэ цөм рүү цутгана.

```mermaid
flowchart TD
    A[Зураг оруулах] --> C[Шугам гаргах<br/>AniLines / Anime2Sketch]
    B[Текст оруулах] --> D[Ойролцоо scaffold<br/>DiffSketcher / CLIPasso<br/>эсвэл аниме diffusion → шугам]
    C --> E[diffvg<br/>координат зураас оптимизац]
    D --> E
    E --> F[Эрэмбэлэгдсэн зураас]
    F --> G[Хамтын координат канвас<br/>дараалан зурах]
    H[Хэрэглэгчийн гар зураас] --> G
    G --> I[AI туслах<br/>AniFaceDrawing / Sketch-RNN гүйцээх]
    I --> G
    G --> J[Эцсийн манга line art]
```

---

## 4. Хоёр горимын дэлгэрэнгүй

### Горим A — Зураг → line art → зураас (цэвэр, өндөр чанартай)

1. **Шугам гаргах (target line art):** *AniLines* (аниме-д тусгай, эхний сонголт) эсвэл *Anime2Sketch* (MIT, амар), эсвэл ControlNet `lineart_anime`.
2. **Зураас болгох (diffvg):** хэдэн зуун Bézier муруйг шугамтай таарах хүртэл оптимизац хийнэ → дарааллаар нь replay = зурах процесс. Дата шаардлагагүй.

### Горим B — Текст → scaffold → интерактив хамтын зураг

1. **Текст → ойролцоо тойм:** хийсвэр sketch (DiffSketcher / CLIPasso) эсвэл хурдан diffusion. *Бүдүүлэг байх нь энд давуу тал.* Цэвэр аниме хүсвэл `текст → аниме diffusion (NoobAI/Illustrious) → шугам → diffvg`.
2. **Хамтын координат канвас:** хэрэглэгч өөрийн зураасаа нэмнэ.
3. **AI туслах:** AniFaceDrawing (сийрэг зураасыг аниме хэсэгт тааруулна), Sketch-RNN маягийн гүйцээлт, diffusion guidance.

---

## 5. Технологийн stack

| Зорилго | Хэрэгсэл |
|---|---|
| Цөм: differentiable vector rendering | **diffvg** |
| Бэлэн аргуудын багц (CLIPasso, VectorFusion, DiffSketcher, SVGDreamer) | **PyTorch-SVGRender** |
| Шугам гаргах | AniLines, Anime2Sketch |
| Текст → аниме зураг (scaffold/target) | NoobAI-XL, Illustrious XL |
| Интерактив sketch туслах | AniFaceDrawing, Sketch-RNN |
| Stroke-painting RL (нэмэлт зам) | Learning to Paint |
| Backend | **Django + Celery + Redis + Channels** |
| Нийтийн демо | **Hugging Face Spaces (Gradio)** |

---

## 6. Дата ба зохиогчийн эрх

- **Бүү scrape хий.** Аниме арт, fan art, "хэрхэн зурах" хичээл бараг бүгд зохиогчийн эрхтэй. Хувийн/судалгаанд эрсдэл бага, **арилжаанд ноцтой**.
- **Хичээлээс сургах нь ажиллахгүй.** Хичээл бол хүнд зориулсан зааварчилгаа, машинд сургах supervision биш. "Дүр бүтээх" мэдлэг pretrained-д аль хэдийн бий.
- **Үнэгүй дата:** *QuickDraw* (CC-BY 4.0, 50 сая зураас) — гэхдээ зөвхөн энгийн doodle, аниме рүү томрохгүй; stroke-completion зан сургахад л тус. Аниме түвшний эрэмбэлсэн зураасны том dataset **байхгүй** → "тэгээс сургах" биш, "ашиглах + fine-tune".

---

## 7. Хөгжүүлэлтийн орчин (GTX 1660)

GTX 1660 = **6GB VRAM, Tensor core байхгүй** → прототипт болно, гэхдээ хязгаартай.

- ✅ **Болно:** diffvg оптимизац, line extraction (512px), SD 1.5 түвшний diffusion, Django апп/логик/UI.
- ⚠️ **Хүндрэлтэй:** SDXL аниме модель (NoobAI/Illustrious, ~8GB+) — offload-той, удаан. DiffSketcher/VectorFusion удаан (Tensor core байхгүй).
- ❌ **Болохгүй:** ямар ч fine-tune/training (12GB+ хэрэгтэй).

**Стратеги:** логик/UI/хөнгөн хэсгийг 1660 дээр локалаар, хүнд diffusion/training-ийг **Kaggle (долоо хоногт ~30 цаг үнэгүй)** эсвэл **Colab** дээр зэрэгцүүлэн ажиллуул.

---

## 8. Деплой архитектур

Django боломжтой, гэхдээ:

- **Удаан ажлыг request дотор бүү ажиллуул.** diffvg/diffusion нь секунд–минут → **Celery + Redis** task queue, background worker дээр гүйцэтгэ.
- **Интерактив канвас → WebSocket:** **Django Channels** (энгийн request/response биш).
- **GPU зардал гол асуудал.** GPU-г Django доторх биш, тусдаа inference service (Replicate / Modal / RunPod) болгож, Django зохион байгуулагч (orchestrator) болго.
- **Эхлэлийн демо:** **Hugging Face Spaces (Gradio)** — Django-оос амар, үнэгүй GPU tier. Хандалт/санал авсны дараа Django-оор бүрэн апп болго.

```mermaid
flowchart LR
    Dev[GTX 1660<br/>локал: UI/логик/diffvg] --> Repo[GitHub repo]
    Train[Kaggle/Colab<br/>хүнд diffusion/training] --> Repo
    Repo --> Demo[HF Space / Gradio<br/>эхний нийтийн демо]
    Demo --> Prod[Django + Channels<br/>+ Celery/Redis]
    Prod --> GPU[GPU inference service<br/>Replicate/Modal/RunPod]
```

---

## 9. Үе шаттай замын зураг

- **Үе 0 — Орчин:** diffvg + PyTorch-SVGRender, Kaggle/Colab GPU.
- **Үе 1 — Горим A MVP:** зураг → line extract → diffvg → replay видео (цөмийг батлана).
- **Үе 2 — Координат канвас UI:** дараалан буудаг, хэрэглэгч мөн зурдаг хамтын канвас.
- **Үе 3 — Горим B:** текст → scaffold → канвас.
- **Үе 4 — Интерактив AI туслах:** AniFaceDrawing / Sketch-RNN гүйцээлт + diffusion guidance.
- **Үе 5 — Деплой:** HF Space демо → Django + Celery + Channels бүрэн апп.

---

## 10. Шударга хүлээлт ба эрсдэл

- **Горим A** найдвартай, цэвэр манга line art өгнө.
- **Горим B** дахь "текстээс цэвэр аниме" нь технологийн хил дээр → pure stroke аргууд стайлдсан/хийсвэр гаргана. Тиймээс **интерактив (хүн засдаг)** загвар зөв.
- Чанартай текст→вектор аргууд **дотроо diffusion ашигладаг** — "generate" завсрын багш болж буцаж ирж магадгүй.
- **GitHub хандалт:** урьдчилан таамаглах боломжгүй. Дийлэнх репо бага анхаарал авдаг; хандалт нь чанараас илүү *демо, README, маркетингаас* хамаарна. Ажиллах **демо (GIF/HF Space)**, цэвэр README, зөв олонлогт (r/StableDiffusion, аниме нийгэмлэг, X) танилцуулах нь гол. Хандалтыг зорилго болгохгүй — сайн жижиг зүйл хийгээд демогоо тавь.

---

## 11. Замдаа тогтоосон гол ойлголтууд

- Зураг **generate** = diffusion (RL биш). Харин **зураас зурдаг painting agent**-д RL тохирно.
- Diffusion-ийг **тэгээс бүү сур** — pretrained ашигла/fine-tune.
- Зурдаг агентыг **хичээлээс бүү сур** — аниме stroke dataset байхгүй.
- Бүх зүйл **координат + diffvg** цөм дээр нэгддэг.

---

## 12. Нөөц / холбоосууд

- diffvg — https://github.com/BachiLi/diffvg
- PyTorch-SVGRender — https://github.com/ximinng/PyTorch-SVGRender
- DiffSketcher — https://github.com/ximinng/DiffSketcher
- VectorFusion — https://vectorfusion.github.io/
- AniLines — https://github.com/zhenglinpan/AniLines-Anime-Lineart-Extractor
- Anime2Sketch — https://github.com/Mukosame/Anime2Sketch
- AniFaceDrawing — https://arxiv.org/abs/2306.07476
- QuickDraw dataset — https://huggingface.co/datasets/quickdraw
- Learning to Paint — https://github.com/hzwer/LearningToPaint
- NoobAI-XL — https://huggingface.co/Laxhar/noobai-XL-1.0
- Django Channels — https://channels.readthedocs.io
- Celery — https://docs.celeryq.dev
