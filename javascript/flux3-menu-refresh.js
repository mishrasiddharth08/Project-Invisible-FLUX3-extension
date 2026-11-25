// Apply completes asynchronously. Refresh menus only after the user's click.
(() => {
    let observer;
    document.addEventListener("click", (event) => {
        if (!event.target.closest?.("#settings_submit")) return;
        const result = document.querySelector("#settings_result");
        if (!result) return;
        observer?.disconnect();
        observer = new MutationObserver(() => {
            observer.disconnect();
            document.querySelector("#forge_refresh_checkpoint")?.click();
        });
        observer.observe(result, {childList: true, subtree: true, characterData: true});
    }, true);
})();
