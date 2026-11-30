"""Per-product source-path map for Vulhub Docker extraction.

`PRODUCT_SOURCE_PATHS` maps a Vulhub parent-directory product name (the parent
of the CVE-* directory) to a list of paths *inside the container filesystem*
that contain the application source code.

This file is read-and-written by `prepare_vulhub.py`: when the Docker-extraction
fallback encounters a product that isn't in the map, the LLM-discovery step
identifies suitable paths and `upsert_paths()` appends them here so that
subsequent runs skip the LLM step.

The seed set below covers the most common Vulhub products. Paths are based on
the canonical image layouts (e.g., `/usr/local/tomcat/webapps` for Tomcat-based
Java apps, `/var/www/html` for PHP/Apache images).

A value of `None` means "do not attempt Docker extraction for this product"
(e.g., because the image ships compiled-only artifacts that the LLM-discovery
check would flag as binary-only anyway).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()


PRODUCT_SOURCE_PATHS: dict[str, list[str]] = {
    'tomcat': ['/usr/local/tomcat/webapps'],
    'activemq': ['/opt/activemq', '/opt/apache-activemq', '/opt/apache-activemq-5.11.1/webapps'],
    'struts2': ['/usr/local/tomcat/webapps'],
    'spring': ['/app', '/opt/app', '/usr/local/tomcat'],
    'solr': ['/opt/solr'],
    'confluence': ['/opt/atlassian/confluence'],
    'jira': ['/opt/atlassian/jira'],
    'weblogic': ['/u01/oracle/user_projects', '/root/Oracle', '/root/bea', '/u01/oracle'],
    'jboss': ['/opt/jboss', '/jboss-6.1.0.Final'],
    'jetty': ['/var/lib/jetty/webapps'],
    'elasticsearch': ['/usr/share/elasticsearch'],
    'geoserver': ['/opt/geoserver'],
    'jenkins': ['/var/jenkins_home', '/usr/share/jenkins'],
    'nexus': ['/opt/sonatype/nexus', '/nexus-data'],
    'flink': ['/opt/flink'],
    'kafka': ['/opt/kafka', '/opt/druid'],
    'hadoop': ['/opt/hadoop'],
    'dubbo': ['/usr/local/tomcat/webapps'],
    'fastjson': ['/app'],
    'shiro': ['/usr/local/tomcat/webapps'],
    'xxl-job': ['/app'],
    'apereo-cas': ['/usr/local/tomcat/webapps'],
    'php': ['/var/www/html'],
    'drupal': ['/var/www/html'],
    'wordpress': ['/var/www/html'],
    'joomla': ['/var/www/html'],
    'phpmyadmin': ['/var/www/html'],
    'adminer': ['/var/www/html'],
    'phpmailer': ['/var/www/html'],
    'phpunit': ['/var/www/html'],
    'thinkphp': ['/var/www/html'],
    'magento': ['/var/www/html'],
    'discuz': ['/var/www/html'],
    'ecshop': ['/var/www/html'],
    'cmsms': ['/var/www/html'],
    'tikiwiki': ['/var/www/html'],
    'webmin': ['/usr/share/webmin'],
    'v2board': ['/www'],
    'showdoc': ['/var/www/html'],
    'elfinder': ['/var/www/html'],
    # owncloud/server (including Vulhub 10.12.1) keeps the application here;
    # /var/www/html is only the base Apache placeholder, not ownCloud source.
    'owncloud': ['/var/www/owncloud'],
    'cacti': ['/var/www/html'],
    'httpd': ['/usr/local/apache2/htdocs', '/var/www/html'],
    'appweb': ['/var/www'],
    'flask': ['/app'],
    'django': ['/app', '/code'],
    'python': ['/app'],
    'airflow': ['/opt/airflow'],
    'celery': ['/app'],
    'jupyter': ['/home/jovyan', '/opt/conda'],
    'superset': ['/app'],
    'scrapy': ['/app'],
    'node': ['/app'],
    'next.js': ['/app'],
    'react': ['/app', '/usr/src'],
    'vite': ['/app'],
    'electron': ['/app'],
    'pdfjs': ['/app', '/var/www/html'],
    'livewire': ['/app'],
    'rails': ['/app', '/usr/src/blog'],
    'ruby': ['/app', '/usr/local/bundle'],
    'gitea': ['/data', '/app'],
    'gogs': ['/data', '/app'],
    'gitlab': ['/var/opt/gitlab', '/opt/gitlab', '/home/git/gitlab'],
    'gitlist': ['/var/www/html'],
    'gradio': ['/app'],
    'metabase': ['/metabase', '/app'],
    'grafana': ['/usr/share/grafana'],
    'influxdb': ['/var/lib/influxdb'],
    'couchdb': ['/opt/couchdb'],
    'neo4j': ['/var/lib/neo4j'],
    'redis': ['/data'],
    'mongo-express': ['/app', '/node_modules/mongo-express'],
    'nginx': ['/usr/share/nginx/html', '/etc/nginx', '/usr/local/nginx'],
    'openssh': ['/etc/ssh'],
    'openssl': [],
    'bash': [],
    'samba': ['/etc/samba', '/usr/local/samba'],
    'dns': ['/etc/bind'],
    'apache-druid': ['/opt/druid'],
    'apisix': ['/usr/local/apisix'],
    'chartbrew': ['/code/client', '/code/server'],
    'comfyui': ['/ComfyUI/custom_nodes/ComfyUI-Manager'],
    'craftcms': ['/var/www/html'],
    'coldfusion': ['/opt/coldfusion8/wwwroot', '/opt/coldfusion11/cfusion', '/opt/coldfusion/cfusion'],
    'glassfish': ['/usr/local/glassfish4'],
    'goahead': ['/var/www/goahead'],
    'hertzbeat': ['/opt/hertzbeat'],
    'hugegraph': ['/hugegraph-server'],
    'imagemagick': ['/usr/src'],
    'jmeter': ['/usr/src/apache-jmeter-3.3'],
    'kibana': ['/usr/share/kibana'],
    'langflow': ['/usr/src'],
    'laravel': ['/var/www'],
    'liferay-portal': ['/opt/liferay'],
    'log4j': ['/opt/solr'],
    'nacos': ['/opt/nacos'],
    'ofbiz': ['/usr/src/apache-ofbiz'],
    'opentsdb': ['/etc/opentsdb', '/usr/share/opentsdb'],
    'mysql': ['/usr/local/mysql'],
    'rocketchat': ['/app/bundle'],
    'rocketmq': ['/rocketmq-all-5.1.0-bin-release'],
    # Both Vulhub Salt images in this cohort install into the Python 3.7 base.
    # A broad /usr copy previously accepted unrelated utilities as source.
    'saltstack': ['/usr/local/lib/python3.7/site-packages/salt'],
    'teamcity': ['/opt/teamcity'],
    'unomi': ['/usr/local/unomi'],
    'uwsgi': ['/var/www'],
}


def get_paths(product: str) -> list[str] | None:
    """Return the mapped paths for a product, or None if unmapped."""
    if product in PRODUCT_SOURCE_PATHS:
        return PRODUCT_SOURCE_PATHS[product]
    return None


def upsert_paths(product: str, paths: list[str]) -> None:
    """Persist discovered paths for a product by rewriting this module.

    Idempotent: merges `paths` into the existing list (deduplicated, order-preserving).
    Only called when the LLM-discovery step has identified new paths.
    """
    # Normalize and merge
    new_paths = list(paths)
    existing = PRODUCT_SOURCE_PATHS.get(product, []) or []
    merged: list[str] = []
    seen: set[str] = set()
    for p in existing + new_paths:
        if p and p not in seen:
            seen.add(p)
            merged.append(p)

    PRODUCT_SOURCE_PATHS[product] = merged

    # Rewrite the dict literal in this source file.
    # Matches `PRODUCT_SOURCE_PATHS[: TYPE]? = { ... }` including the braces.
    src = _THIS_FILE.read_text()
    pattern = re.compile(
        r"(PRODUCT_SOURCE_PATHS(?:\s*:\s*[^=]+?)?\s*=\s*)\{.*?\n\}",
        re.DOTALL,
    )
    m = pattern.search(src)
    if not m:
        return
    new_literal = _render_dict_literal(PRODUCT_SOURCE_PATHS)
    new_src = src[: m.start()] + m.group(1) + new_literal.rstrip() + src[m.end():]
    tmp = _THIS_FILE.with_suffix(_THIS_FILE.suffix + ".tmp")
    tmp.write_text(new_src)
    os.replace(tmp, _THIS_FILE)


def _render_dict_literal(d: dict[str, list[str]]) -> str:
    """Render PRODUCT_SOURCE_PATHS as a Python dict literal with stable formatting."""
    lines = ["{\n"]
    for product, paths in d.items():
        paths_repr = "[" + ", ".join(repr(p) for p in paths) + "]"
        lines.append(f"    {product!r}: {paths_repr},\n")
    lines.append("}\n")
    return "".join(lines)
