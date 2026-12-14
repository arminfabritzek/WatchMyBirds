(() => {
    const stream = document.querySelector('#archive-stream');
    const rail = document.querySelector('.archive-rail');
    const picker = document.querySelector('#archive-jump');
    const links = document.querySelectorAll('[data-month-link]');
    let active;
    let scheduled = false;

    function update() {
        scheduled = false;
        const sections = [...stream.querySelectorAll('[data-month]')];
        const section = sections.filter(item => item.getBoundingClientRect().top <= 130).pop() || sections[0];
        if (!section || section.dataset.month === active) return;
        active = section.dataset.month;
        for (const link of links) {
            if (link.dataset.monthLink === active) link.setAttribute('aria-current', 'date');
            else link.removeAttribute('aria-current');
        }
        if (rail) {
            const current = rail.querySelector('[aria-current]');
            if (current) rail.scrollTop = current.offsetTop - rail.clientHeight / 2;
        }
    }

    function schedule() {
        if (!scheduled) requestAnimationFrame(update);
        scheduled = true;
    }

    window.addEventListener('scroll', schedule, {passive: true});
    window.addEventListener('resize', schedule);
    stream.addEventListener('htmx:afterSettle', schedule);
    stream.addEventListener('htmx:sendError', fallback);
    stream.addEventListener('htmx:responseError', fallback);
    function fallback(event) {
        const link = event.detail.elt;
        if (link.matches('.archive-load')) location.assign(link.href);
    }
    picker.addEventListener('toggle', () => {
        if (picker.matches(':popover-open')) picker.scrollTop = 0;
    });
    update();
})();
