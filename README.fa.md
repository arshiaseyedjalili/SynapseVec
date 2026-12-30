<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/synapsevec-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/synapsevec-logo-light.svg" />
    <img alt="SynapseVec — موتور پیشرفته بردار ۱۲ وجه ذهنی و ریکامندیشن قابل‌کنترل هوش مصنوعی" src="./assets/synapsevec-logo-light.svg" width="580" />
  </picture>

  <br /><br />
  <img src="./assets/synapsevec-hero-banner.jpg" width="100%" alt="SynapseVec — 12-Dimensional Geodesic Mental-Space Architecture" />

  <h3>موتور بردار ۱۲ وجه ذهنی (12D Mental Space) و سیستم ریکامندیشن چندهدفه و قابل‌کنترل هوش مصنوعی</h3>
  <p><em>Fast Greedy MAP DPP · کالیبراسیون Steck KL · رفع سوگیری محبوبیت IPS/SNIPS · بندیت آنلاین ۱۲بُعدی LinUCB · کنترل کامل ورودی و خروجی در زمان اجرا</em></p>

  <p>
    <a href="./README.md"><strong>English (README.md)</strong></a> &nbsp;|&nbsp; <strong>فارسی (نسخه کامل)</strong>
  </p>

  <p>
    <img src="https://img.shields.io/badge/TypeScript-5.7-2563EB?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
    <img src="https://img.shields.io/badge/Core-Zero%20LLM%20Dependency-059669?style=flat-square" alt="Zero LLM Dependency" />
    <img src="https://img.shields.io/badge/Tests-13%2F13%20Passing-059669?style=flat-square" alt="13/13 Tests Passing" />
    <img src="https://img.shields.io/badge/Latency-0.72ms%20P95-0F172A?style=flat-square" alt="0.72ms P95" />
    <img src="https://img.shields.io/badge/NDCG%405-0.9889-2563EB?style=flat-square" alt="NDCG@5 0.9889" />
    <img src="https://img.shields.io/badge/License-MIT-D97706?style=flat-square" alt="MIT License" />
  </p>
</div>

---

## پیش‌نمایش ویدیویی و معرفی زنده سیستم

<p align="center">
  <img src="./assets/synapsevec-intro.gif" alt="ویدیو معرفی تعاملی SynapseVec و بنچمارک پارتو" width="100%" />
</p>

<p align="center">
  <sub>🎬 ویدیو معرفی کامل HD (فرمت MP4 با نرخ ۳۰ فریم بر ثانیه): <a href="./assets/synapsevec-intro.mp4"><strong>مشاهده / دانلود <code>assets/synapsevec-intro.mp4</code></strong></a> &nbsp;·&nbsp; اجرای استودیوی تعاملی: <code>npm start</code> ← <code>http://localhost:4012</code></sub>
</p>

---

<div dir="rtl">

## چرا SynapseVec؟ (لبه علمی و مهندسی پروژه)

**SynapseVec** یک موتور هوشمند، قطعی (Deterministic) و زیرمیلی‌ثانیه‌ای (**`0.72ms P95`**) برای **تشخیص شباهت چندموجودیتی و ریکامندیشن قابل‌کنترل (Steerable RecSys)** است که کاربران، پست‌ها، فعالیت‌ها و متن‌های آزاد را در یک **فضای برداری ۱۲ وجهی ذهنی و رفتاری** ($[0, 1]^{12}$) نگاشت می‌کند — بدون هیچ وابستگی اجباری به LLMهای بیرونی در هسته اصلی.

برخلاف موتورهای توصیه‌گر جعبه‌سیاه که صرفاً بر اساس نرخ کلیک تاریخی (CTR) بهینه‌سازی می‌شوند و باعث ایجاد **اتاق پژواک (Echo Chamber)**، **سوگیری محبوبیت (Popularity Bias)** و **بی‌عدالتی نمایش تولیدکنندگان محتوا** می‌شوند، معماری SynapseVec شش الگوریتم مرزی و داوری‌شده در کنفرانس‌های برتر هوش مصنوعی (**NeurIPS، ACM RecSys، ICML، WWW، SIGIR**) را به همراه دو لایه حاکمیتی صریح (**صفحه کنترل ورودی** و **صفحه کنترل خروجی**) در اختیار مهندس و پژوهشگر می‌گذارد:

1. **کنترل دقیق ورودی‌ها (`input_control`):** تغییر وزن هر یک از ۱۲ محور ذهنی در لحظه بدون نیاز به آموزش مجدد مدل، کنترل وزن ترکیب ۵ منبع سیگنال (تله‌متری، پست‌ها، فعالیت‌ها، بیو و نیت نشست فعلی)، تنظیم نیمه‌عمر زوال زمانی سیگنال‌های مثبت و منفی، فیلترهای سخت پیش از رتبه‌بندی (فرمت، تگ، سن محتوا، تولیدکننده)، و انتخاب استراتژی Cold-Start.
2. **کنترل دقیق خروجی‌ها (`output_control`):** انتخاب زنده الگوریتم بهینه‌سازی پارتو (**`pareto_hybrid`**، **`dpp`**، **`calibrated_kl`**، **`mmr`**)، تنظیم مستقیم ضرایب علمی ($\beta$، $\gamma$، $\eta$، $\alpha$، $\lambda$)، اعمال سقف سخت تعداد محتوا به ازای هر تولیدکننده برای کاهش شاخص جینی (Exposure Gini)، تضمین سهم حداقلی برای محتوای دم‌دراز (Long-Tail)، فایروال حریم خصوصی بدون نشت PII، و کنترل شکل Payload خروجی.

</div>

---

## لبه علمی (Frontier AI RecSys Stack)

| لایه معماری | الگوریتم و فرمولاسیون ریاضی | مرجع علمی بین‌المللی | پارامتر کنترل زنده |
| :--- | :--- | :--- | :--- |
| **فضای یکپارچه ۱۲ وجهی** | تله‌متری لگاریتمی + اشباع نمایی معنایی + مقداردهی اولیه قطعی FNV-1a | فضای متریک کران‌دار $[0, 1]^{12}$ | `dimension_weights`، `signal_fusion`، `cold_start_mode` |
| **تنوع هندسی حداکثری** | **Fast Greedy MAP Determinantal Point Process (DPP)** با تجزیه تدریجی Cholesky ($\log\det L_S$) | Chen et al., *NeurIPS 2018* | `rerank_strategy: "dpp"`، `dpp_quality_beta` |
| **کالیبراسیون توزیعی** | **واگرایی هموار Steck KL-Divergence** به صورت $C_{\text{KL}}(p \,\|\, \tilde{q}_S)$ روی تمام ۱۲ محور ذهنی | Steck, *ACM RecSys 2018* | `rerank_strategy: "calibrated_kl"`، `calibration_gamma` |
| **رفع سوگیری محبوبیت** | **وزن‌دهی عکس احتمال خلاف‌واقع (IPS)** + تخمین‌گر آف‌لاین **SNIPS** | Schnabel et al., *ICML 2016* | `popularity_debias_eta`، `min_long_tail_share` |
| **کاوش آنلاین (Online Learning)** | **بندیت زمینه‌ای ۱۲بُعدی (`LinUCB`)** با به‌روزرسانی دقیق ماتریس معکوس Sherman–Morrison با پیچیدگی $O(d^2)$ | Li et al., *WWW 2010* | `bandit_exploration_alpha`، `POST /v1/bandit/feedback` |
| **کنترل تکرار و خستگی** | **حداکثر ارتباط حاشیه‌ای (Greedy MMR)** + جریمه خستگی تولیدکننده و سقف سخت نویسنده | Carbonell & Goldstein, *SIGIR 1998* | `relevance_lambda`، `max_items_per_author` |
| **عدالت و حریم خصوصی** | محاسبه شاخص نابرابری نمایش (**Exposure Gini**) + **فایروال Zero-PII** (`strict_firewall` / `anonymize_all`) | ممیزی عدالت چندسویه | `privacy_mode`، `response_contract` |

---

## ۱۲ محور متعامد فضای ذهنی (12D Mental Space)

هر کاربر، پست، فعالیت و متن آزاد روی این ۱۲ بُعد استاندارد در بازه $[0, 1]$ تصویر می‌شود تا شباهت کسینوسی، زاویه‌ای و اقلیدسی به شکل شفاف و قابل‌تفسیر (Explainable AI) محاسبه شود:

| شماره | کلید فنی (`MentalDimensionKey`) | عنوان فارسی | دامنه معنایی و رفتاری |
| :---: | :--- | :--- | :--- |
| ۱ | `physical_vitality` | نشاط و انرژی بدنی | دویدن، تمرین بدنی، استقامت، انرژی فیزیکی |
| ۲ | `sleep_recovery` | خواب و ریکاوری | کیفیت خواب، ریکاوری، ریتم شبانه‌روزی، آرام‌سازی شبانه |
| ۳ | `mindfulness_calm` | ذهن‌آگاهی و آرامش | مدیتیشن، تنفس آگاهانه، سکون، کاهش استرس |
| ۴ | `social_connection` | پیوند و تعامل اجتماعی | جامعه، کار تیمی، روابط، قدردانی جمعی |
| ۵ | `creative_expression` | بیان خلاقانه | طراحی، عکاسی، هنر، نویسندگی، موسیقی |
| ۶ | `intellectual_focus` | تمرکز فکری و عمق | کار عمیق، مطالعه، پژوهش علمی، تحلیل مسئله |
| ۷ | `emotional_openness` | گشودگی عاطفی | خودبازتابی، ژورنال‌نویسی، همدلی، بیان احساسات |
| ۸ | `stress_resilience` | تاب‌آوری در برابر استرس | مدیریت فشار، پایداری روانی، بازگشت از خستگی |
| ۹ | `habit_consistency` | پایداری و نظم عادت‌ها | استمرار روزانه، چک‌این، انضباط شخصی، ریتم پایدار |
| ۱۰ | `nature_outdoors` | طبیعت و فضای باز | کوهنوردی، طبیعت‌گردی، نور صبحگاهی، هوای آزاد |
| ۱۱ | `purpose_meaning` | هدفمندی و معنا | رسالت فردی، معناجویی، رشد بلندمدت، ارزش‌ها |
| ۱۲ | `tech_innovation` | فناوری و نوآوری | هوش مصنوعی، مهندسی نرم‌افزار، متن‌باز، سیستم‌های پیشرفته |

---

## گالری تصاویر و معماری سیستم

### ۱. مقایسه تجربی جبهه پارتو (۴ استراتژی) و صفحه کنترل دوگانه ورودی/خروجی
<p align="center">
  <img src="./assets/pareto-frontier-comparison.png" alt="نمودار جبهه پارتو ۴ استراتژی و صفحه کنترل ورودی و خروجی SynapseVec" width="100%" />
</p>

### ۲. استودیوی علمی تعاملی (Swiss Scientific Monograph) — هندسه ۱۲ بُعدی
<p align="center">
  <img src="./assets/synapsevec-workbench-preview.png" alt="استودیوی هندسه ۱۲ وجهی SynapseVec" width="100%" />
</p>

### ۳. صفحه زنده کنترل ورودی‌ها و خروجی‌ها در زمان اجرا (`Tab 3`)
<p align="center">
  <img src="./assets/studio-controllable-recsys.png" alt="صفحه کنترل ورودی و خروجی در استودیوی SynapseVec" width="100%" />
</p>

### ۴. دیاگرام کامل معماری خط لوله پردازشی
<p align="center">
  <img src="./assets/architecture-diagram.svg" alt="معماری فنی خط لوله SynapseVec" width="100%" />
</p>

---

## ابزار خط فرمان تخصصی (`synapsevec` CLI)

<p align="center">
  <img src="./assets/cli-showcase.png" alt="نمایش ترمینال CLI تخصصی SynapseVec" width="100%" />
</p>

<div dir="rtl">

ابزار CLI تخصصی **`synapsevec`** (موجود در `src/cli/synapsevec.ts`) به شما اجازه می‌دهد بدون نوشتن حتی یک خط کد، تمام پارامترهای کنترل ورودی، کنترل خروجی، بندیت آنلاین، خوشه‌بندی و بنچمارک را از ترمینال اجرا کنید و خروجی ساختاریافته `--json` را مستقیماً به پایپ‌لاین‌های CI یا سرویس‌های دیگر متصل کنید:

</div>

```bash
# ۱. ریکامندیشن با الگوریتم DPP + هدایت زنده محورهای خواب و آرامش + سقف ۱ پست برای هر نویسنده
npm run cli -- recommend --user usr_elena --strategy dpp --steer sleep_recovery=1.8,mindfulness_calm=1.6 --eta 0.6 --max-author 1 --k 5

# ۲. اجرای پریست کالیبراسیون دقیق Steck روی پست‌ها، افراد و فعالیت‌ها با ناشناس‌سازی کامل و خروجی JSON
npm run cli -- recommend --user usr_elena --preset steck_strict_calibration --target all --privacy anonymize_all --json

# ۳. نگاشت هر متن آزاد به فضای برداری ۱۲ وجه ذهنی [0, 1]^12
npm run cli -- encode-text "Morning 5K tempo run followed by deep-work open-source AI engineering"

# ۴. مقایسه دقیق دو کاربر (شباهت کسینوسی، زاویه‌ای، اقلیدسی، محورهای هم‌افزا و واگرا)
npm run cli -- compare usr_elena usr_marcus

# ۵. ثبت بازخورد پاداش برای بندیت آنلاین ۱۲بُعدی LinUCB و بررسی وضعیت عدم‌قطعیت پسین
npm run cli -- bandit feedback --entity post_101 --reward 1.0
npm run cli -- bandit state

# ۶. کشف خوشه‌های رفتاری با k-Means++ قطعی و اجرای بنچمارک کامل ۴ استراتژی
npm run cli -- cluster --k 3
npm run cli -- benchmark
```

---

## نتایج تجربی و تأییدشده بنچمارک (`npm run benchmark`)

تمام اعداد زیر به صورت واقعی و تکرارپذیر روی مجموعه آزمون مرجع با **۱۳/۱۳ تست موفق**، بدون هیچ تماس LLM خارجی اندازه‌گیری شده‌اند:

| استراتژی رتبه‌بندی مجدد | NDCG@5 ↑ (دقت) | ILD ↑ (تنوع درون‌لیستی) | Steck KL ↓ (خطای کالیبراسیون) | Exposure Gini ↓ (نابرابری) | DPP Log-Det ↑ (حجم پوشش) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pareto_hybrid`** *(پیش‌فرض متعادل)* | **`0.9889`** | `0.1697` | `0.0330` | `0.1333` | `10.28` |
| **`dpp`** *(Fast Greedy MAP)* | `0.9537` | **`0.2151`** *(+۲۷٪ تنوع)* | **`0.0328`** | `0.0667` | **`12.13`** |
| **`calibrated_kl`** *(Steck RecSys '18)* | **`0.9889`** | `0.1678` | `0.0334` | `0.0667` | `10.61` |
| **`mmr`** *(Greedy MMR)* | `0.9800` | `0.1696` | `0.0367` | **`0.0500`** | `10.79` |

### تضمین‌های عملیاتی و عملکردی
- **مطلوبیت خلاف‌واقع SNIPS:** **`0.9112`**
- **میانگین معکوس رتبه (MRR):** **`1.0000`**
- **پوشش محورهای ۱۲گانه (Axis Coverage):** **`91.67%`** (`۱۱` از `۱۲` محور)
- **نشت اطلاعات شخصی در فایروال حریم خصوصی (PII Leaks):** **`0`** (تضمین‌شده در CI)
- **تأخیر استنتاج (Latency):** **`0.553 ms` میانه (P50)** و **`0.720 ms` صدک ۹۵ (P95)** با نرخ اصابت کش L1 برابر **`99.0%`**

---

## راهنمای شروع سریع (استودیو، SDK و REST API)

### ۱. نصب و اجرای استودیوی تعاملی و سرویس REST

```bash
npm install
npm start
# مشاهده استودیوی تعاملی: http://localhost:4012
# رفتن مستقیم به صفحه کنترل ورودی/خروجی: http://localhost:4012/?tab=detector
```

### ۲. اجرای تست‌ها و ساخت نسخه نهایی

```bash
npm run typecheck   # بررسی سخت‌گیرانه تایپ‌ها
npm run build       # کامپایل کتابخانه و باینری CLI در پوشه dist
npm test            # اجرای هر ۱۳ تست خودکار (ریاضی ۱۲بُعدی، DPP، KL، IPS/SNIPS، LinUCB، حریم خصوصی، کنترل‌ها، CLI)
npm run benchmark   # اجرای بنچمارک ۴ استراتژی پارتو و خوشه‌بندی k-Means++
```

### ۳. مثال استفاده در TypeScript SDK با کنترل هم‌زمان ورودی و خروجی

```ts
import { createSampleDataset, recommendControlled, sharedContextualBandit, encodePost } from 'synapsevec';

const dataset = createSampleDataset();
const user = dataset.users[0];

const res = recommendControlled(user, dataset, {
  target: 'all',
  // صفحه کنترل ورودی: هدایت محورها، نیمه‌عمر زمانی و فیلترهای پیش از رتبه‌بندی
  input_control: {
    dimension_weights: { sleep_recovery: 1.8, mindfulness_calm: 1.5, physical_vitality: 0.7 },
    temporal_decay: { session_half_life_min: 30, negative_feedback_half_life_days: 10 },
    candidate_filters: { allowed_formats: ['reflection', 'audio', 'task_log'], max_age_days: 14 },
    cold_start_mode: 'deterministic_fnv1a',
  },
  // صفحه کنترل خروجی: انتخاب الگوریتم، وزن‌های پارتو، سقف عدالت و قرارداد پاسخ
  output_control: {
    rerank_strategy: 'dpp', // 'pareto_hybrid' | 'dpp' | 'calibrated_kl' | 'mmr'
    objectives: {
      dpp_quality_beta: 2.0,
      calibration_gamma: 0.35,
      popularity_debias_eta: 0.65,
      bandit_exploration_alpha: 0.30,
    },
    constraints: { limit: 6, max_items_per_author: 1, min_long_tail_share: 0.35 },
    privacy_mode: 'strict_firewall',
    response_contract: { include_vectors: false, include_pareto_metrics: true, include_control_audit: true },
  },
});

// بستن حلقه یادگیری آنلاین بندیت ۱۲بُعدی LinUCB پس از تعامل کاربر
if (res.posts?.[0]) {
  sharedContextualBandit.recordReward(encodePost(res.posts[0].post), 1.0);
}
```

---

## مستندات تکمیلی (فارسی و انگلیسی)

- **[`docs/CONTROL_AND_USAGE_GUIDE.fa.md`](./docs/CONTROL_AND_USAGE_GUIDE.fa.md)** — راهنمای کامل و خط‌به‌خط فارسی برای کنترل هر پارامتر ورودی و خروجی، ۵ پریست علمی، مثال‌های `curl` و دستورات کامل CLI.
- **[`docs/CONTROL_AND_USAGE_GUIDE.md`](./docs/CONTROL_AND_USAGE_GUIDE.md)** — راهنمای کامل انگلیسی کنترل ورودی/خروجی و یکپارچه‌سازی.
- **[`docs/CLI_REFERENCE.md`](./docs/CLI_REFERENCE.md)** — مرجع کامل تمام ۱۰ دستور و پرچم‌های CLI تخصصی `synapsevec`.
- **[`docs/MATHEMATICAL_SPECIFICATION.md`](./docs/MATHEMATICAL_SPECIFICATION.md)** — مشخصات رسمی ریاضی، اثبات‌ها، معادلات DPP / Steck KL / IPS / SNIPS / Sherman–Morrison LinUCB و منابع آکادمیک.
