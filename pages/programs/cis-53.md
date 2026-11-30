---
layout: blog
title: Merritt College CIS 53 - Intrusion Detection (Fall 2026)
permalink: /cis-53/
last_modified_at: 2026-11-30T00:00:00Z
---
<br/>
<h1 class="title">CIS 53 Intrusion Detection in Depth (Merritt College)</h1>

Intrusion Detection (Fall 2026)

CIS 53 - Intrusion Detection In-Depth is a hands-on course on finding and investigating network-based threats. Students read packets, flows and logs, write and test detections with Wireshark, Zeek, Suricata, Sigma and Scapy, and use threat intelligence, MITRE ATT&CK and ATLAS to explain what they find. AI runs through the course three ways: attacks on AI systems, attacks that use AI, and detection work done with AI. The course ends with a multi-level Final (open book, evidence-based) and a Presentation Final where each student presents a company they researched, an incident they chose, and a Final level they solved.

Some additional important links below:
- Earlier classes: [Fall 2024 CIS 53 Class](/2024-fall-cis-53)
- [Merritt College Cybersecurity Path - PDF](/assets/pdf/2024-merritt-career-path.pdf)
- [Microsoft Cybersecurity Grant](https://www.lastmile-ed.org/microsoftcybersecurityscholarship)
- [Collegiate Pentest Competition](https://cp.tc/), [Western Region Collegiate Defense Competition](https://wrccdc.org/), [NCL](https://nationalcyberleague.org/competition)
- Preparation for the competitions [TryHackMe](https://tryhackme.com/), [HackTheBox](https://www.hackthebox.com/)

<br/>
<section>
<div class="container">
    <div class="columns is-multiline is-mobile is-centered">
        <div class="column is-half">
            <figure class="image">
            <img src="{{site.url}}{{site.baseurl}}assets/images/merritt-cis-53.jpg"/>
            </figure>
        </div>
        <div class="column is-half">
        <p class="has-text-left">
            <div>
                <span class="tag is-danger">In Session!</span>
                <br/> <br/>
                <span class="tag is-info">Fridays 9:00 a.m.-12:00 p.m. PT, online</span>
                <br/> <br/>
                <span class="tag is-info">Oct 23 - Dec 4, 2026</span>
                <br/> <br/>
            </div>
            </p>
        </div>
    </div>
</div>
</section>

<br/>
<h1 class="title">Program details</h1>
<table class="table is-bordered is-striped">
    <thead>
        <td>Session</td><td>Description</td><td>Due / Notes</td><td>Slides</td><td>Recording</td>
    </thead>
    <tbody>
    {% for session in site.data.merritt-cis53-schedule %}
    <tr>
        <td><a id="{{session.session | url_encode}}" href="#{{session.session | url_encode}}">{{session.session}}</a></td>
        <td>{{session.desc}}</td>
        <td>{{session.notes | newline_to_br}}</td>
        <td>{% if session.slides_link != "" %}<a href="{{session.slides_link}}" class="tag is-info">Slides</a>{% endif %}</td>
        <td>{% if session.recording_link != "" %}<a href="{{session.recording_link}}" class="tag is-info">Recording</a>{% endif %}</td>
    </tr>
    {% endfor %}
    </tbody>
</table>
<br/>
<hr/>
Last Updated: {{page.last_modified_at}}
