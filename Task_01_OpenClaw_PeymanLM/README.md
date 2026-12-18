# Task 01 - Connecting PeymanLM to OpenClaw

این پروژه یک bridge سازگار با OpenAI API برای اتصال آزمایشی مدل PeymanLM به OpenClaw می‌سازد.

## نتیجه فنی

- endpointهای `GET /v1/models` و `POST /v1/chat/completions` پیاده‌سازی شده‌اند.
- حالت `--mock` برای آزمون پروتکل بدون فایل بزرگ مدل وجود دارد.
- حالت واقعی، چک‌پوینت `checkpoint_latest.pt`، توکنایزر و معماری PeymanLM را بارگذاری می‌کند.
- نوت‌بوک Colab یک tunnel موقت می‌سازد تا OpenClaw روی ویندوز به مدل روی GPU کولب وصل شود.

## محدودیت مهم

context واقعی PeymanLM برابر ۲۵۶ توکن است. مقدار ۱۶۳۸۴ در نمونه تنظیمات فقط برای عبور از حداقل بررسی OpenClaw است و bridge ورودی را به ظرفیت واقعی مدل محدود می‌کند. بنابراین اتصال حمل‌ونقل قابل نمایش است، اما این مدل فعلاً برای agent loop کامل، tool calling و استفاده تولیدی مناسب نیست.

## آزمون محلی بدون مدل

```powershell
python peyman_openai_server.py --mock
python test_client.py
```

## اجرای واقعی در Colab

نوت‌بوک `notebooks/PeymanAI_Week7_OpenClaw.ipynb` را باز کنید، مسیر چک‌پوینت Google Drive را بررسی و سلول‌ها را به‌ترتیب اجرا کنید. URL و کلید موقت نمایش‌داده‌شده را فقط برای دموی کوتاه استفاده کنید.

## امنیت انتشار

چک‌پوینت، API key، URL موقت tunnel، اطلاعات Google Drive و تنظیمات شخصی OpenClaw در مخزن قرار نگرفته‌اند.

## منابع رسمی

- https://docs.openclaw.ai/start/onboarding-overview
- https://docs.openclaw.ai/gateway/local-models
- https://docs.openclaw.ai/install
