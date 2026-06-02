"""
browser_capture.py
------------------
Uses Playwright (headless Chromium) to open a real URL, find instances of
the highlighted text on the page, visually highlight them with JavaScript,
scroll to each one, take a full-page screenshot, and return the screenshot
images along with the bounding box coordinates of the highlighted word
(needed for the pan-and-zoom camera effect).
"""

import os
import re
import random
from PIL import Image
from io import BytesIO


def capture_highlighted_screenshots(url, highlighted_text, viewport_width=1920, viewport_height=1080, max_screenshots=10):
    """
    Opens the URL in a headless browser, highlights every instance of
    `highlighted_text`, scrolls to each one, and takes a screenshot.

    Returns:
        screenshots: list of dicts with keys:
            - 'image': PIL.Image of the screenshot
            - 'highlight_bbox': dict with 'x', 'y', 'width', 'height' of the
              highlighted word relative to the screenshot (viewport coords)
        error: error string or None
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None, "Playwright is not installed. Run: pip install playwright && playwright install chromium"

    screenshots = []
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={'width': viewport_width, 'height': viewport_height},
                device_scale_factor=2,  # Retina-quality screenshots
            )
            page = context.new_page()
            
            # Navigate to the URL
            try:
                page.goto(url, wait_until='networkidle', timeout=15000)
            except Exception as e:
                browser.close()
                return None, f"Failed to load page: {e}"
            
            # Wait a bit for any lazy-loaded content
            page.wait_for_timeout(1000)

            # Close cookie banners and popups that might overlay content
            _dismiss_popups(page)

            # Inject JS to find and highlight all instances of the text
            # This uses a TreeWalker to find text nodes containing our phrase,
            # wraps them in a <mark> element with a unique class, and returns
            # the count and bounding rects.
            escaped_text = highlighted_text.replace("'", "\\'").replace('"', '\\"')
            
            highlight_count = page.evaluate(f"""() => {{
                const text = "{escaped_text}";
                const walker = document.createTreeWalker(
                    document.body,
                    NodeFilter.SHOW_TEXT,
                    null,
                    false
                );
                
                let node;
                const matchNodes = [];
                
                while (node = walker.nextNode()) {{
                    if (node.nodeValue && node.nodeValue.toLowerCase().includes(text.toLowerCase())) {{
                        matchNodes.push(node);
                    }}
                }}
                
                let count = 0;
                for (const textNode of matchNodes) {{
                    const parent = textNode.parentNode;
                    if (!parent || parent.tagName === 'SCRIPT' || parent.tagName === 'STYLE') continue;
                    
                    const nodeText = textNode.nodeValue;
                    const regex = new RegExp('(' + text.replace(/[.*+?^${{}}()|[\\]\\\\]/g, '\\\\$&') + ')', 'gi');
                    
                    if (!regex.test(nodeText)) continue;
                    regex.lastIndex = 0;
                    
                    const fragment = document.createDocumentFragment();
                    let lastIndex = 0;
                    let match;
                    
                    while ((match = regex.exec(nodeText)) !== null) {{
                        // Add text before match
                        if (match.index > lastIndex) {{
                            fragment.appendChild(document.createTextNode(nodeText.substring(lastIndex, match.index)));
                        }}
                        
                        // Add highlighted match
                        const mark = document.createElement('mark');
                        mark.className = 'tmcv-highlight';
                        mark.setAttribute('data-tmcv-index', count);
                        mark.style.backgroundColor = '#FFFF00';
                        mark.style.color = '#000000';
                        mark.style.padding = '2px 4px';
                        mark.style.borderRadius = '3px';
                        mark.style.fontWeight = 'bold';
                        mark.textContent = match[1];
                        fragment.appendChild(mark);
                        
                        lastIndex = regex.lastIndex;
                        count++;
                    }}
                    
                    // Add remaining text
                    if (lastIndex < nodeText.length) {{
                        fragment.appendChild(document.createTextNode(nodeText.substring(lastIndex)));
                    }}
                    
                    parent.replaceChild(fragment, textNode);
                }}
                
                return count;
            }}""")

            if highlight_count == 0:
                browser.close()
                return None, f"Highlighted text '{highlighted_text}' not found on the page."

            print(f"  Found {highlight_count} instances of '{highlighted_text}' on the page.")
            
            # Limit to max_screenshots
            indices = list(range(highlight_count))
            if len(indices) > max_screenshots:
                indices = random.sample(indices, max_screenshots)

            for idx in indices:
                # Scroll to the highlight element and get its bounding rect
                bbox = page.evaluate(f"""(idx) => {{
                    const el = document.querySelector('mark.tmcv-highlight[data-tmcv-index="' + idx + '"]');
                    if (!el) return null;
                    
                    // Scroll element into center of viewport
                    el.scrollIntoView({{ behavior: 'instant', block: 'center', inline: 'center' }});
                    
                    // Get bounding rect after scroll
                    const rect = el.getBoundingClientRect();
                    return {{
                        x: rect.x,
                        y: rect.y,
                        width: rect.width,
                        height: rect.height,
                        centerX: rect.x + rect.width / 2,
                        centerY: rect.y + rect.height / 2
                    }};
                }}""", idx)
                
                if not bbox:
                    continue

                # Small delay for scroll to settle
                page.wait_for_timeout(200)
                
                # Take screenshot
                screenshot_bytes = page.screenshot(type='png')
                img = Image.open(BytesIO(screenshot_bytes))
                
                screenshots.append({
                    'image': img,
                    'highlight_bbox': bbox
                })
            
            browser.close()

    except Exception as e:
        return None, f"Browser capture error: {e}"

    if not screenshots:
        return None, "No screenshots could be captured."
    
    print(f"  Captured {len(screenshots)} screenshots with highlighted text.")
    return screenshots, None


def _dismiss_popups(page):
    """Try to dismiss common cookie banners / popup overlays."""
    selectors = [
        'button[id*="cookie" i][id*="accept" i]',
        'button[class*="cookie" i][class*="accept" i]',
        'button[id*="consent" i]',
        'a[id*="cookie" i][id*="accept" i]',
        '[aria-label*="Accept" i]',
        '[aria-label*="accept" i]',
        'button:has-text("Accept")',
        'button:has-text("Accept All")',
        'button:has-text("Accept all")',
        'button:has-text("I agree")',
        'button:has-text("Got it")',
        'button:has-text("OK")',
    ]
    for sel in selectors:
        try:
            el = page.query_selector(sel)
            if el and el.is_visible():
                el.click()
                page.wait_for_timeout(300)
                break
        except Exception:
            continue
