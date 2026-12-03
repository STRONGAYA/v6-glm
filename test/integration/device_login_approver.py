"""Approve a Keycloak device-flow login over plain HTTP.

The vantage6 5.x client logs in through Keycloak's device flow and opens the
verification URL with Python's ``webbrowser.open()``, which honours the
``BROWSER`` environment variable. Point ``BROWSER`` at a small wrapper that
runs this module with the interpreter that runs the test suite (so
``requests`` is available), and the login completes headlessly:

    #!/usr/bin/env python3   <- replace with the test suite's interpreter
    import sys
    sys.path.insert(0, <directory of this file>)
    from device_login_approver import main
    sys.exit(main(sys.argv[1]))

The script scrapes Keycloak's login HTML, so a Keycloak theme change can
break it. Acceptable for an internal check; fragile as a long-lived CI gate.
Credentials come from V6_SANDBOX_USER / V6_SANDBOX_PASSWORD (default
admin/admin, the sandbox defaults).
"""

import html
import os
import re
import sys
from urllib.parse import urljoin

import requests


def main(url: str) -> int:
    s = requests.Session()

    def step(method, target, **kw):
        for _ in range(8):
            # Keycloak marks its cookies Secure even on http://localhost, and
            # requests then refuses to send them back (HTTP 400 "Restart login
            # cookie not found"). Clear the flag before every request.
            for c in s.cookies:
                c.secure = False
            r = s.request(method, target, allow_redirects=False, timeout=30, **kw)
            if not r.is_redirect:
                return r
            method, target, kw = "GET", urljoin(r.url, r.headers["Location"]), {}
        return r

    page = step("GET", url)
    for _ in range(4):
        form = re.search(r'<form[^>]*action="([^"]+)"', page.text)
        if not form:
            break
        names = re.findall(r'<input[^>]*name="([^"]+)"', page.text)
        action = urljoin(page.url, html.unescape(form.group(1)))
        if "username" in names:
            data = {
                "username": os.environ.get("V6_SANDBOX_USER", "admin"),
                "password": os.environ.get("V6_SANDBOX_PASSWORD", "admin"),
                "credentialId": "",
            }
        else:  # consent page
            data = {
                n: (
                    re.search(rf'name="{re.escape(n)}"[^>]*value="([^"]*)"', page.text)
                    or [0, ""]
                )[1]
                for n in names
                if n != "cancel"
            }
            data["accept"] = "Yes"
        page = step("POST", action, data=data)
    return 0 if page.status_code == 200 and "uccess" in page.text else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
